#pragma once

#include "mtmd-step-reuse.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "mtmd-model.h"
#include "upscale-window-fork.h"
#include "mtmd-stage.h"
#include "mtmd-stage-card.h"
#include "mtmd-split-card.h"
#include "mtmd-lane-card.h"
#include "latent-look-fork.h"
#include "mtmd-subcontext.h"

#include <atomic>
#include <cstdint>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// Picture generation with Qwen-Image-2.1, FLUX.2 klein, Krea 2 and Stable Diffusion, video generation with Wan, ported from stable-diffusion.cpp (see licenses/)

// the shift of the noise levels for a picture of n_tokens latent tokens, it grows with the picture
float mtmd_gen_image_shift(int n_tokens);

// noise levels of the flow-matching steps for a picture of n_tokens latent tokens: n_steps values falling from 1, then 0
// shift: 0 = computed from n_tokens
// terminal: noise level of the last step, the others are stretched to it; 0 = as they come
std::vector<float> mtmd_gen_image_sigmas(int n_steps, int n_tokens, float shift = 0.0f, float terminal = 0.02f);

// the shift of FLUX.2, which also grows with fewer steps
float mtmd_gen_image_shift_flux(int n_tokens, int n_steps);

// the shift of Krea 2 before its distillation
float mtmd_gen_image_shift_krea(int n_tokens);
// of Ideogram 4.6, for its scheduler logit_normal
float mtmd_gen_image_shift_ideogram(int n_tokens);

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
    int cols     = 0;            // of the picture to make, for a network of convolutions
    std::vector<int32_t> which;  // of FLUX.2, for each token: 10, 20, ... = of the first, the second, ... given picture, else 0. Empty: none is given
    int n_given  = 0;            // of Ideogram and FLUX.3: tokens of the given pictures, the first ones behind the text. Those of Ideogram hold 2 x 2 latent tokens

    int n_tokens() const { return (int) pos[0].size(); }
};

// slots: one value for each row of the text encoder, 0 = text, i = the i-th input picture (from 1)
// sizes: rows and columns of latent tokens of the input pictures, the picture to make comes last
// throws when the slots do not match the pictures; four latent tokens take the place of one row
mtmd_gen_image_layout mtmd_gen_image_layout_build(const std::vector<int32_t> & slots, const std::vector<std::pair<int, int>> & sizes);

// the sequence of FLUX.2: n_text rows of the prompt, then the given pictures, then the one to make (sizes: rows and columns of each); its positions are row, column and place in the text
mtmd_gen_image_layout mtmd_gen_image_layout_flux(int n_text, int rows, int cols);
mtmd_gen_image_layout mtmd_gen_image_layout_refs(int n_text, const std::vector<std::pair<int, int>> & sizes);

// width and height of about `area` pixels with the proportions of a picture, both a multiple of 32
std::pair<int, int> mtmd_gen_image_fit_size(int width, int height, int64_t area);

// normal noise as torch draws it with a new generator on a CUDA card: Philox4x32-10 with a counter per value, so a seed gives the same noise on every system
// draw: 0 for the first noise of a seed, then 1, 2 and so on for more of it
std::vector<float> mtmd_gen_image_philox(uint64_t seed, size_t n, uint32_t draw = 0);
// what a stage gave, its mean and spread in the log. false: some are no numbers
bool mtmd_gen_image_numbers(const char * what, const std::vector<float> & x);

// [tokens] per channel to [channels] per token
std::vector<float> mtmd_gen_image_pack(const std::vector<float> & planes, int n_channels);

// keys and values of the tokens before the picture to make, F16 [head size, heads, tokens] for each layer: they do not change over the steps
struct mtmd_gen_image_prefix {
    std::vector<ggml_tensor *> k;
    std::vector<ggml_tensor *> v;
    bool filled = false; // a pass has written them
};

// [channels, width, height, frames] to tokens of patch x patch cells (the cells of a token follow each other row by row, each with all its channels), and back
std::vector<float> mtmd_gen_image_patchify(const std::vector<float> & cells, int n_channels, int width, int height, int patch);
std::vector<float> mtmd_gen_image_unpatchify(const std::vector<float> & tokens, int n_channels, int width, int height, int patch);

// one cell or token after the other: its n_a values of a, then its n_b values of b
std::vector<float> mtmd_gen_image_join(const std::vector<float> & a, int n_a, const std::vector<float> & b, int n_b);

// the output of the VAE decoder, [width / patch, height / patch, n_colors * patch * patch, frames] in [-1, 1], as RGBA bytes; false: a value is not a number
// solid: a fourth color is left out, else it says how solid a pixel is
bool mtmd_gen_image_to_rgba(const std::vector<float> & pixels, int width, int height, int n_frames, int patch, int n_colors, uint8_t * rgba, bool solid = true);

// where the tiles of a row of n cells begin: each has `tile` cells, neighbours share at least `overlap`, the last one ends at n
std::vector<int> mtmd_gen_image_tiles(int n, int tile, int overlap);
struct mtmd_gen_image_tile { int w, h; };
// the tile sizes for w x h cells with an overlap of a quarter tile, the least work first: all tiles together compute the fewest cells
std::vector<mtmd_gen_image_tile> mtmd_gen_image_tile_ways(int w, int h);
// share of cell i of a tile that begins at `start`: falls to a side where a neighbour takes over. The shares of a cell do not add up to 1, the sum divides them
float mtmd_gen_image_tile_share(int n, int tile, int overlap, int start, int i);

// frames that go through the VAE together: the first one alone, then groups of 4
std::vector<int> mtmd_gen_image_frame_groups(int n_frames);
// latent frames for each run of the decoder, which reads n_ahead of the next run beside them: all but the last one have n_group
std::vector<int> mtmd_gen_image_latent_groups(int n_frames, int n_group, int n_ahead);
// LTX turns its heads by the time in seconds and the pixels: [3, tokens] and, for the values of a row, [3, width / 2]
void mtmd_gen_image_ltx_add_end(std::vector<int32_t> pos[3], int n_frames); // the rows of a picture that is the last of n_frames, behind those of the first frame
std::vector<float> mtmd_gen_image_ltx_places(const std::vector<int32_t> pos[3]);
std::vector<float> mtmd_gen_image_ltx_freqs(int n_dims, int width);
int mtmd_gen_image_ltx_sound_rows(int n_frames);                                                // 25 rows a second at 24 frames
std::vector<float> mtmd_gen_image_ltx_sound_places(int n_rows);                                  // as the places of the clip, with a time only: [3, rows]
std::vector<float> mtmd_gen_image_ltx_time_freqs(int width);                                     // [3, width / 2]: only the time turns the values, where clip and sound read each other
std::vector<float> mtmd_gen_image_ltx_sound_pack(const std::vector<float> & planes);             // [16 tones, rows, 8 channels] to [128, rows]
static constexpr int mtmd_gen_image_ltx_sound_values = 128, mtmd_gen_image_ltx_sound_tones = 16; // of a row of sound
std::vector<float> mtmd_gen_image_hann_up(int ratio);                                            // [15, ratio]: from the 15 values around a place to the new ones there, at ratio times the rate

// MiniMax H3. Its clips have 17 * n + 5 frames, 5 latent frames for each 17 of them and 2 for the rest
int mtmd_gen_image_h3_latent_frames(int n_frames);
int mtmd_gen_image_h3_sound_steps(int n_frames); // latent sound: 40 a second at 24 frames, two channels of them are rows of the network
// the sound follows its own noise levels, both come from one schedule with a shift of 12 for the clip and 3 for the sound
float mtmd_gen_image_h3_sound_level(float sigma);
// time, row and column of all rows, each direction behind the other: the prompt, a given first frame if there is one, the sound of both channels, the clip of rows x cols tokens
constexpr float mtmd_gen_image_h3_fine = 4096.0f; // the kernels take whole numbers: at the highest speed a place is off by 1 / 8192 of a radian at most
std::vector<float> mtmd_gen_image_h3_places(int n_text, bool given, int n_sound_steps, int n_latent_frames, int rows, int cols);
static constexpr size_t mtmd_gen_image_h3_sound_values = 32; // of a row of sound
// MiniMax H3 image: the noise levels its steps were trained for, how much each of its output heads counts in a step from one of them to another, and for each time (0 to 1) how much of
// each of the n_grid rows of its table of times is read
inline constexpr float mtmd_gen_image_h3_levels[7] = { 1.0f, 0.9675236940383911f, 0.8875485062599182f, 0.75f, 0.5327739119529724f, 0.23200887441635132f, 0.0f };
std::vector<float> mtmd_gen_image_h3_heads(float sigma, float next);
std::vector<float> mtmd_gen_image_h3_curve(const std::vector<float> & times, int n_grid);
// the sampler carries the sound on the levels of the clip, where its way is straight too. In front of the network the first n values of x change to the level of the sound, behind it the velocity
// of the sound, from the same values, to that of what the sampler carries. The last one of these is 4 times the sound
void mtmd_gen_image_h3_sound_in(std::vector<float> & x, size_t n, float sigma);
void mtmd_gen_image_h3_sound_out(std::vector<float> & v, const std::vector<float> & x, size_t n, float sigma);
// its sound decoder doubles the values of a channel before each wave function: from the 12 values of the filter to a matrix of 7 values around a place, for the first and the second new one
std::vector<float> mtmd_gen_image_h3_up(const std::vector<float> & filter);
// what the heads of its decoder turn by, for w x h cells of n_frames and 5 more rows: [3 directions x 8 speeds, rows]
std::vector<float> mtmd_gen_image_h3_angles(int w, int h, int n_frames, bool in_time = true); // in_time: false: the picture model's decoder, whose heads turn by row and column alone
// share of pixel i of a tile of n pixels, of which `before` and `after` lie on its neighbours: those of two neighbours add up to 1
float mtmd_gen_image_h3_share(int i, int n, int before, int after);
// where the tiles of its decoder begin on a side of n cells, as stable-diffusion.cpp places them: near a quarter of overlap, never three on one cell
std::vector<int> mtmd_gen_image_h3_tiles(int n, int tile);

// rope positions of the tokens of a clip: time, row, column
void mtmd_gen_image_video_positions(int n_frames, int rows, int cols, std::vector<int32_t> pos[3]);

// noise levels of a flow-matching model by the name of the schedule, n_steps values and a 0 at the end; shift > 1 spends more steps on the high levels, 0 = the levels of Stable Diffusion
// throws with the known names when the name is unknown
std::vector<float> mtmd_gen_image_schedule(const std::string & name, int n_steps, float shift);

// Stable Diffusion adds noise to a picture without making the picture weaker: x = picture + sigma * noise. Our noise level s mixes them: x = (1 - s) * picture + s * noise.
// Both are the same up to a factor, with sigma = s / (1 - s), and a step of a sampler from one level to the next leads to the same place
struct mtmd_gen_image_sd_level {
    float sigma;
    float scale; // x times it is what the network reads
    float time;  // of the 1000 levels of the training, the network reads it
};
mtmd_gen_image_sd_level mtmd_gen_image_sd_level_of(float s);
float mtmd_gen_image_sd_sigma(int level); // of the training, 0 to 999
// what the network gives for its input x, the noise or its own velocity, to our velocity noise - picture
void mtmd_gen_image_sd_velocity(const mtmd_gen_image_sd_level & level, bool v_prediction, const std::vector<float> & x, std::vector<float> & out);

// a list of noise levels from the user: falls from at most 1, a missing 0 at the end is added; throws when it does not
std::vector<float> mtmd_gen_image_own_sigmas(std::vector<float> sigmas);

// index of the first step that runs when a picture is changed with this strength, 1 = all steps run
int mtmd_gen_image_first_step(int n_steps, float strength);

// the noise x becomes what a run reads at its first noise level s: weaker noise, and the rest of the picture to change when there is one.
// Stable Diffusion starts below 1 without a picture too: noise at full strength stays behind in the result
void mtmd_gen_image_start(std::vector<float> & x, const std::vector<float> & init, float s);

// velocity of x at a noise level; the step lets a model of several parts choose one
using mtmd_gen_image_predict = std::function<bool(const std::vector<float> & x, float sigma, int step, std::vector<float> & v)>;

struct mtmd_gen_image_run {
    std::vector<float> sigmas;                         // from the first noise level to the last one
    mtmd_gen_image_predict predict;
    std::function<void(std::vector<float> & x)> noise; // replaces x by new normal noise
    float eta = 0.0f;                                  // share of new noise in each step, for the samplers that add noise
};

struct mtmd_gen_image_sampler {
    const char * name;
    bool (*sample)(std::vector<float> & x, const mtmd_gen_image_run & run); // takes x to the last noise level, false when a prediction fails
    int   n_calls; // of the model in a step; the step to 0 needs one, for some the step from 1 too
    bool  noisy;   // reads eta
    float eta;     // the default
};
// throws with the known names when the name is unknown
const mtmd_gen_image_sampler & mtmd_gen_image_sampler_get(const std::string & name);
const std::vector<mtmd_gen_image_sampler> & mtmd_gen_image_samplers();
std::vector<std::string> mtmd_gen_image_schedule_names();

using mtmd_gen_image_weights = std::map<std::string, ggml_tensor *>;

// the last input frames of each convolution over time: a clip that goes through the VAE in groups gives the same frames as in one piece
struct mtmd_gen_image_history {
    std::map<std::pair<size_t, std::string>, ggml_tensor *> frames; // of each lane: F16 [width, height, channels, 2 or 1], zero before the first group
    std::vector<ggml_context *> ctx;                                // of each lane, set: a graph that asks for a missing entry creates it there
    bool in_ram = false;                                            // the entries lie in RAM: each is read and written once per group of frames
};

// what the graphs share, the weights are looked up by name
struct mtmd_gen_image_graph {
    static constexpr float conv_range = 128.0f; // the convolutions of a VAE read their input in F16, whose range its large activations exceed
    const mtmd_gen_image_weights & weights;
    ggml_context_ptr ctx0_ptr;
    ggml_context * ctx0;
    ggml_cgraph * gf;

    // > 1: a network computes the tokens of each layer in so many runs, with the same result and less work memory
    int n_chunks = 1;

    // > 0: the network has only so many of its layers, to time them
    int n_layers = 0;
    int layers_of(int all) const { return n_layers > 0 ? std::min(n_layers, all) : all; }

    // what the layers between the first and the last one add to the rows of the tokens, kept on each card from the last step that computed them (--moe stepreuse)
    struct middle {
        std::vector<ggml_tensor *> seen, added; // of each lane, [n_embd, rows]: what went into them then, and what they added
        bool take = false;                      // the graph adds that instead of computing them
    };
    const middle * mid = nullptr; // set: the graph keeps or takes it, and tells how far the rows are from the kept ones: "change_in_i" and, computed, "change_added_i"
                                  // [2] for each lane, the squares of the difference and of the new values

    // the rows of tokens that a card computes: from the one before up to `to`, with its own tensors of the weights. Empty: one card computes all
    struct lane { const mtmd_gen_image_weights * weights; int to; };
    std::vector<lane> lanes;
    std::function<void(size_t i_lane, ggml_tensor * op)> place; // set with the lanes: the operation runs on that card

    explicit mtmd_gen_image_graph(const mtmd_gen_image_weights & weights);
    void make_room(size_t n_lanes, int n_pieces = 1); // for the operations of so many lanes and pieces, before anything is built
    virtual ~mtmd_gen_image_graph() = default;

protected:
    // f(from, to) for the runs of n tokens, the results behind each other along dimension 1
    ggml_tensor * in_chunks(int64_t n, const std::function<ggml_tensor * (int64_t from, int64_t to)> & f) const;
    // what f builds runs on the card of this lane and reads its weights; n: rows of all lanes
    void on_lane(size_t i, const std::function<void(int from, int to)> & f);
    std::vector<lane> lanes_of(int n) const { return lanes.empty() ? std::vector<lane>{ { &weights, n } } : lanes; }
    const mtmd_gen_image_weights * lane_weights = nullptr; // of the lane that is built
    size_t                         lane_now     = 0;       // that one
    int                            lane_rows    = 0;       // of all lanes
    ggml_tensor *                  lane_last    = nullptr; // the last tensor that has its card

    ggml_tensor * weight(const std::string & name) const;
    ggml_tensor * product(ggml_tensor * w, ggml_tensor * x) const; // w * x of a layer. Sums in half precision will do: where a pass has many tokens some GPUs are fastest in it
    bool          has(const std::string & name) const;
    virtual ggml_tensor * conv(ggml_tensor * x, const std::string & name, int stride = 1, int pad = 1) const;
    ggml_tensor * input(ggml_type type, const char * name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) const;
    ggml_cgraph * finish(ggml_tensor * out) const;
    // x: the rows of a lane behind the first layer, and before the last one, in pieces that follow each other
    std::vector<ggml_tensor *> middle_begins(size_t i_lane, std::vector<ggml_tensor *> x) const;
    void                       middle_ends(size_t i_lane, const std::vector<ggml_tensor *> & x) const;
    std::vector<ggml_tensor *> cut_as(const std::vector<ggml_tensor *> & x, ggml_tensor * kept) const;
    void tell_change(const std::string & name, const std::vector<ggml_tensor *> & before, const std::vector<ggml_tensor *> & now) const;
    // x: [head size, heads, tokens], each head turns dims[i] values by the position "inp_pos_i"; its first n_still values stay
    ggml_tensor * rope(ggml_tensor * x, ggml_tensor * const pos[3], const int dims[3], float base = 10000.0f, int n_still = 0, float scale = 1.0f) const; // scale: of the positions
};

// what turns pixels into the latent and back; sizes and levels come from the weights
struct mtmd_graph_vae : mtmd_gen_image_graph {
    mtmd_gen_image_history * history; // nullptr: the first group is the only one

    mtmd_graph_vae(const mtmd_gen_image_weights & weights, mtmd_gen_image_history * history = nullptr) : mtmd_gen_image_graph(weights), history(history) {}

    virtual int  n_channels()  const = 0; // values of a latent cell
    virtual int  n_colors()    const = 0; // 3, or 4 with an alpha channel
    virtual int  n_patch()     const = 0; // side of the pixel square that is one input cell
    virtual int  n_downscale() const = 0; // pixels per latent cell in each direction
    virtual bool by_cells()    const = 0; // lanes can divide the cells
    virtual int  n_time()      const { return 4; } // frames per latent frame; the first one is alone
    virtual int  n_group()     const { return 1; } // latent frames that the decoder makes at once
    virtual int  n_ahead()     const { return 0; } // of the next group, which it reads beside them
    // n_ahead: of n_frames, the last ones
    virtual ggml_cgraph * build_encode(int width, int height, int n_frames, bool first, int n_ahead = 0) = 0;
    virtual ggml_cgraph * build_decode(int width, int height, int n_frames, bool first, int n_ahead = 0) = 0;

protected:
    ggml_tensor * kept(const std::string & name, const ggml_tensor * like, int64_t n_past) const;
    ggml_tensor * frames_of(ggml_tensor * x, int64_t first, int64_t n, int64_t step = 1) const;
    ggml_tensor * avg_down(ggml_tensor * x, int64_t n_out, int factor_t, int factor_s = 2) const;
    ggml_tensor * spread(ggml_tensor * x, int64_t w, int64_t h, int factor_s, bool first) const;
};

// the picture and video VAE of the Wan 2.2 family
struct mtmd_graph_wan_vae : mtmd_graph_vae {
    using mtmd_graph_vae::mtmd_graph_vae;

    int  n_channels()  const override;
    int  n_colors()    const override;
    int  n_patch()     const override;
    int  n_downscale() const override;
    bool by_cells()    const override { return true; }
    bool has_shortcuts() const; // around what halves and doubles the picture

    // "inp_pixels" [width / n_patch, height / n_patch, n_colors * n_patch * n_patch, frames] in [-1, 1] to "out" [n_channels, cells, latent frames]
    // first: the group holds the first frame alone, else a multiple of 4 frames, and one latent frame for each 4 of them
    ggml_cgraph * build_encode(int width, int height, int n_frames, bool first, int n_ahead = 0) override;
    // the other way, n_frames: latent frames. The lanes divide the cells of the longer side, no card reads what another one computes
    ggml_cgraph * build_decode(int width, int height, int n_frames, bool first, int n_ahead = 0) override;

private:
    int n_levels(const std::string & name) const;
    ggml_tensor * conv_time(ggml_tensor * x, const std::string & name, bool first, int pad = 1, int stride_t = 1) const;
    ggml_tensor * norm(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * resnet(ggml_tensor * x, const std::string & name, bool first) const;
    ggml_tensor * middle(ggml_tensor * x, const std::string & name, bool first) const;
    ggml_tensor * dup_up(ggml_tensor * x, int64_t n_out, int factor_t, bool first) const;
};

// the picture VAE of FLUX.2: a latent cell is a token, 2 x 2 cells of 32 channels behind each other in each channel. That of Stable Diffusion is the same with single cells of 4 channels.
// shortcut: one GPU, its norms read all cells of the picture; share their sums between the GPUs when large pictures come
struct mtmd_graph_flux_vae : mtmd_graph_vae {
    using mtmd_graph_vae::mtmd_graph_vae;

    std::string encoder = "vae.encoder"; // SUPIR has a second one

    int  n_channels()  const override;
    int  n_colors()    const override { return 3; }
    int  n_patch()     const override { return 1; }
    int  n_downscale() const override;
    bool by_cells()    const override { return false; }
    ggml_cgraph * build_encode(int width, int height, int n_frames, bool first, int n_ahead = 0) override;
    ggml_cgraph * build_decode(int width, int height, int n_frames, bool first, int n_ahead = 0) override;

protected:
    int side() const; // cells of a token in each direction
    int n_levels(const std::string & name) const;
    ggml_tensor * norm(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * resnet(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * middle(ggml_tensor * x, const std::string & name) const;
};

// that of SeedVR2: the same with convolutions over time, and a clip goes in groups of 4 frames as with the Wan VAE
struct mtmd_graph_seedvr2_vae : mtmd_graph_flux_vae {
    using mtmd_graph_flux_vae::mtmd_graph_flux_vae;

    int n_downscale() const override { return 1 << (n_levels("vae.decoder.up") - 1); }
    ggml_cgraph * build_encode(int width, int height, int n_frames, bool first, int n_ahead = 0) override;
    ggml_cgraph * build_decode(int width, int height, int n_frames, bool first, int n_ahead = 0) override;

    int n_clips = 1; // 2: the second has its input, its output and its history on the second GPU

private:
    bool begins = true; // the group is the first frame
    ggml_cgraph * each_clip(const std::function<ggml_tensor *(const std::string & of)> & build);
    ggml_tensor * conv(ggml_tensor * x, const std::string & name, int stride = 1, int pad = 1) const override;
};

// the video VAE of LTX 2.3
// shortcut: one GPU, each side of a cut would compute 23 of 24 cells again at 768 pixels; share them when larger clips come
struct mtmd_graph_ltx_vae : mtmd_graph_vae {
    using mtmd_graph_vae::mtmd_graph_vae;

    int  n_channels()  const override;
    int  n_colors()    const override { return 3; }
    int  n_patch()     const override { return 4; }
    int  n_downscale() const override { return 32; }
    bool by_cells()    const override { return false; }
    int  n_time()      const override { return 8; }
    int  n_group()     const override { return 3; }
    int  n_ahead()     const override { return 1; }
    ggml_cgraph * build_encode(int width, int height, int n_frames, bool first, int n_ahead = 0) override;
    ggml_cgraph * build_decode(int width, int height, int n_frames, bool first, int n_ahead = 0) override;

private:
    using conv_t = std::function<ggml_tensor * (ggml_tensor *, const std::string &)>;
    ggml_tensor * conv_time(ggml_tensor * x, const std::string & name, bool first, int n_ahead) const;
    ggml_tensor * conv_still(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * kernels(const std::string & name, const std::function<ggml_tensor * (int)> & frames) const; // frames(k): what kernel k reads
    ggml_tensor * norm(ggml_tensor * x, float eps) const;
    // the blocks of the encoder or decoder; resize(x, name of its convolution, factor of the frames, of the sides)
    ggml_tensor * levels(ggml_tensor * x, const std::string & part, const conv_t & conv, const std::function<ggml_tensor * (ggml_tensor *, const std::string &, int, int)> & resize) const;
};

// a pass of the image model: the picture with one text
struct mtmd_gen_image_pass {
    const mtmd_gen_image_layout * layout;
    int n_text;
    const mtmd_gen_image_prefix * prefix; // nullptr, or written by the pass; once it is filled the pass runs the noisy picture alone and has no input of the tokens before it
};

struct mtmd_graph_qwen_image : mtmd_gen_image_graph {
    const mtmd_model & model;

    mtmd_graph_qwen_image(const mtmd_model & model, const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights), model(model) {}

    // the passes of a step at one noise level: "inp_latent" (the input pictures, then the noisy picture), "inp_text", "inp_time", "inp_pos_*" and "inp_mask_*"
    // (by the first token of the text in all passes) to "out", the velocity of the noisy picture [n_channels, tokens]. Inputs and output of the passes follow each other.
    // Each matrix multiplies the tokens of all passes at once: one that waits in RAM is sent once for all of them. Only the attention is separate
    ggml_cgraph * build_velocity(const std::vector<mtmd_gen_image_pass> & passes);
};

// what keeps a sum of n_rows values in half precision, each with a weight of 1/8 at most, below the largest one of them: a power of two, which rounds nothing
float mtmd_half_sum_scale(int n_rows);

// A network over passes of a prompt and a picture whose rows attend to each other. Each GPU has a range of the rows and computes it in pieces, which add their results where the rows lie
struct mtmd_graph_rows : mtmd_gen_image_graph {
    const mtmd_model & model;

    mtmd_graph_rows(const mtmd_model & model, const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights), model(model) {}

    int  n_given = 0;         // Ideogram, FLUX.3: of the rows of the picture, those of given ones (mtmd_gen_image_layout::n_given)
    bool given = false;       // FLUX.2: pictures are given, "inp_pos_3" says which (mtmd_gen_image_layout::which)
    std::vector<int> n_texts; // rows of text of each pass: a prompt and what the picture must not show are seldom of one length. Empty: as many as the graph is built for

protected:
    struct piece_t { // rows of one pass, counted from the first one of the lane
        int pass, from, to;
        bool image; // of the picture, else of the text. Not set where both are treated alike
        bool given = false;                          // of a given picture, where those are treated in another way (n_given)
        ggml_tensor * x = nullptr;                   // these rows as the last addition left them
        ggml_tensor * q = nullptr, * mlp = nullptr;  // of the layer that is built. mlp: what else it needs behind the attention
    };
    struct lane_t {
        int from = 0, to = 0;
        ggml_tensor * pos[3] = {};
        ggml_tensor * which = nullptr; // as inp_which
        std::vector<piece_t> pieces;
        ggml_tensor * k = nullptr, * v = nullptr; // of the layer that is built, [head size, heads, rows]
    };
    ggml_tensor * inp_which = nullptr; // the place of a row's picture among those that are given, it turns the values before those of inp_pos. nullptr: all are 0
    int n_image = 0, n_tokens = 0; // of a pass: rows of the picture, all rows of the longest one
    int text_before(int pass) const;                                            // rows of text of the passes before it
    int first_of(int pass) const { return text_before(pass) + pass * n_image; } // its first row
    std::vector<lane_t> ls;
    // The attention adds up its values in half precision, each with a weight of 1/8 at most (FATTN_KQ_MAX_OFFSET): many rows that are alike can pass its largest number, 65504. true: the values
    // go in times mtmd_half_sum_scale. For models with large values
    bool large_values = false;
    float value_scale() const { return large_values ? mtmd_half_sum_scale(n_tokens) : 1.0f; }

    void rows_begin(int n_text, int n_image, int n_passes);
    ggml_tensor * rows(ggml_tensor * x, int64_t from, int64_t to) const;
    std::vector<piece_t> cut(const lane_t & l, int size, bool apart) const;
    void in_new_pieces(lane_t & l, bool apart) const;                                  // x of all pieces of a lane, cut anew
    void lane_begins(lane_t & l, int from, int to, ggml_tensor * const inp_pos[3]) const; // in pieces of text or picture
    int  row_of(const lane_t & l, const piece_t & c) const;                            // the first one, in the input of its kind
    ggml_tensor * turned(const lane_t & l, const piece_t & c, ggml_tensor * x, const int dims[3], float base, float scale = 1.0f) const;
    void keep(lane_t & l, piece_t & c, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const; // of a piece, for the attention of all lanes. q: nullptr where nobody reads the result
    void attend(lane_t & l, const std::function<void(piece_t & c, ggml_tensor * out)> & then, bool apart = false) const; // apart: text sees text, the given pictures themselves and the picture itself, in pieces of one kind
    void add(piece_t & c, ggml_tensor * more) const;
    void middle(size_t i_lane, int il, int last, ggml_tensor ** more = nullptr); // more: other rows of this width that the layers change
    ggml_tensor * of_lanes(int first, int end, ggml_tensor * lane_t::* which) const; // these rows of the keys or values of all lanes
    ggml_cgraph * finish_lanes(const std::function<ggml_tensor * (size_t i_lane, ggml_tensor * x)> & head, ggml_tensor * front = nullptr); // of the picture's rows. front: goes before them
};

struct mtmd_graph_flux : mtmd_graph_rows {
    using mtmd_graph_rows::mtmd_graph_rows;
    static constexpr int n_text_least = 512; // rows of text: a shorter prompt is filled up with padding, which the model reads

    // passes at one noise level, each of n_text rows of the prompt and n_image tokens: "inp_text", "inp_latent", "inp_time" and "inp_pos_*" (mtmd_gen_image_layout_flux) to
    // "out", the velocity of the picture. Inputs and output of the passes follow each other
    ggml_cgraph * build_velocity(int n_text, int n_image, int n_passes = 1);
};

// FLUX.3 klein: its first layers know text and picture apart from each other, the others have the same matrices for both. The text is always seen as free of noise
struct mtmd_graph_flux3 : mtmd_graph_rows {
    using mtmd_graph_rows::mtmd_graph_rows;
    static constexpr int n_text_step = 80; // the rows of a prompt are filled up to a multiple of it with padding, which the model reads

    // as mtmd_graph_flux. "inp_time": the noise at the start of the step, 0, and at its end; "inp_pos_*": in halves, rows and columns are half a place apart
    ggml_cgraph * build_velocity(int n_text, int n_image, int n_passes = 1);
};

struct mtmd_graph_krea : mtmd_graph_rows {
    using mtmd_graph_rows::mtmd_graph_rows;
    // as mtmd_graph_flux: passes of n_text rows of the prompt and n_image tokens. "inp_latent": the 2 x 2 cells of a token behind each other, each with all its values, as "out" gives them
    // back. "inp_text": the inputs of the layers of the text model behind each other in each row. "inp_pos_0" and "inp_pos_1": row and column
    ggml_cgraph * build_velocity(int n_text, int n_image, int n_passes = 1);
};

// Ideogram 4.6: one row of layers over the prompt and the picture. Each token is turned by three places at once, whose frequencies alternate
struct mtmd_graph_ideogram : mtmd_graph_rows {
    using mtmd_graph_rows::mtmd_graph_rows;
    static constexpr int n_layers_text = 13; // whose states are behind each other in a row of the prompt
    static constexpr int image_place = 65536; // of the first token of the picture, whatever the length of the prompt
    // as mtmd_graph_krea, with the places of mtmd_gen_image_layout_ideogram: "inp_pos_0" of the token, "inp_pos_1" and "inp_pos_2" of its row and column
    ggml_cgraph * build_velocity(int n_text, int n_image, int n_passes = 1);
};
mtmd_gen_image_layout mtmd_gen_image_layout_ideogram(int n_text, const std::vector<std::pair<int, int>> & sizes); // sizes: as mtmd_gen_image_layout_refs
std::vector<float> mtmd_gen_image_ideogram_given(const std::vector<float> & latent, int rows, int cols, int n_values); // the latent tokens of a given picture as its network reads them, 2 x 2 in a row

// Z-Image: layers of the text and of the picture alone, then one row of layers over both
struct mtmd_graph_z_image : mtmd_graph_rows {
    using mtmd_graph_rows::mtmd_graph_rows;
    static constexpr int n_step = 32; // the rows of the text and those of the picture are filled up to a multiple of it. A row of zeros is padding, in whose place the model puts a row of its own
    // Ming-Image has these layers too, but no padding, and only the first rows of its text go through the matrix for text: the others have the width of the network
    static constexpr int n_asked = 256;
    // as mtmd_graph_krea, with the places of mtmd_gen_image_layout_z_image: "inp_pos_0" of the token in the text, "inp_pos_1" and "inp_pos_2" of its row and column
    ggml_cgraph * build_velocity(int n_text, int n_image, int n_passes = 1);
};
// n_text: with its padding. The padding of the picture is counted as tokens of it
mtmd_gen_image_layout mtmd_gen_image_layout_z_image(int n_text, int rows, int cols);
// of Ming-Image: without padding, the picture has the places that it had with it
mtmd_gen_image_layout mtmd_gen_image_layout_ming(int n_text, int rows, int cols);

// MOSS-Image: two layers of the text alone, then one row of layers over the text and the picture
struct mtmd_graph_moss_image : mtmd_graph_rows {
    using mtmd_graph_rows::mtmd_graph_rows;
    static constexpr int layer_left_out = 22; // of the pass without the prompt: the guidance then moves away from a worse picture
    int first_pass = 0; // of those in the graph, among the passes of the step: the one with the prompt, then the one without
    // as mtmd_graph_krea, with the places of mtmd_gen_image_layout_moss_image: "inp_pos_0" of the token in the text, "inp_pos_1" and "inp_pos_2" of its row and column
    ggml_cgraph * build_velocity(int n_text, int n_image, int n_passes = 1);
    // x: [head size, heads, rows]. Value i of a head turns with the one half a head behind it; a quarter of the pairs each by the index of a picture to edit (0), the place in the text, the row
    // and the column, which are given in halves
    static ggml_tensor * turned_by(ggml_context * ctx, ggml_tensor * x, ggml_tensor * const pos[3]);
};
// in halves: the middle of the picture is the place 0 of rows and columns
mtmd_gen_image_layout mtmd_gen_image_layout_moss_image(int n_text, int rows, int cols);

// the tokens of a prompt for CLIP, without begin and end
std::vector<int32_t> mtmd_gen_image_clip_tokens(const std::string & text);
// in runs of n_places with a begin and an end each, at least one. pad_with_end: what fills the last one up, else zeros
std::vector<int32_t> mtmd_gen_image_clip_chunks(const std::vector<int32_t> & tokens, bool pad_with_end);

struct mtmd_graph_clip : mtmd_gen_image_graph {
    using mtmd_gen_image_graph::mtmd_gen_image_graph;
    static constexpr int n_places = 77; // tokens it reads at once

    // "inp_tokens_0", for XL "inp_tokens_1", "inp_end" (the row of the end of the first run) and "inp_sizes" (height and width before it was cut, of the cut, of the picture), "inp_mask" and
    // "inp_place" to "out", the rows that the network reads. For XL the last two rows hold one vector: the meaning of the prompt and the sizes
    ggml_cgraph * build(int n_chunks);

private:
    ggml_tensor * norm(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * linear(ggml_tensor * x, const std::string & name) const;
};

// Ming-Image: the text encoder, a language model that reads the prompt and then rows which ask it for the picture
struct mtmd_graph_ming_text : mtmd_gen_image_graph {
    using mtmd_gen_image_graph::mtmd_gen_image_graph;
    static constexpr int n_asked = mtmd_graph_z_image::n_asked; // rows that ask
    static constexpr int n_turns = 32;  // pairs of a head that turn by the place of a row

    // "inp_tokens", "inp_cos" and "inp_sin" (mtmd_gen_image_ming_rows), "inp_mask" and "inp_place" (0, 1, ... of the rows that asked) to "out": these rows, then those of the prompt.
    // The first kind is narrower, the rest of it is zeros
    ggml_cgraph * build(int n_prompt);
    // The experts lie in 8 groups. Only those of the 4 groups whose two best ones are the best together may be used. asked: [experts, rows]. 0 for these, far below all others for the rest
    static ggml_tensor * outside_groups(ggml_context * ctx, ggml_tensor * asked);

private:
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * normed(const std::string & name, ggml_tensor * x, float eps) const;
    ggml_tensor * mlp(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * attention(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask) const;
    ggml_tensor * experts(const std::string & name, ggml_tensor * x, int first) const; // first: of the rows that ask
};
struct mtmd_gen_image_ming_rows {
    std::vector<int32_t> tokens;
    std::vector<float> cos, sin; // n_turns of each row
};
mtmd_gen_image_ming_rows mtmd_gen_image_ming_places(const std::vector<int32_t> & prompt);
std::vector<int32_t> mtmd_gen_image_ming_tokens(const std::string & tokenizer_json, int n_vocab, const std::string & prompt);

struct mtmd_graph_sd : mtmd_gen_image_graph {
    const mtmd_model & model;

    mtmd_graph_sd(const mtmd_model & model, const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights), model(model) {}

    // passes at one noise level, each of n_text rows of the prompt and width x height cells: "inp_text", "inp_latent" [channels, cells] and "inp_time" to "out", what the network
    // was trained to give. Inputs and output of the passes follow each other
    ggml_cgraph * build_velocity(int n_text, int width, int height, int n_passes = 1);
    ggml_tensor * attention(ggml_tensor * x, ggml_tensor * from, const std::string & name, int n_head) const;

private:
    ggml_tensor * velocity(ggml_tensor * inp_latent, ggml_tensor * inp_text, ggml_tensor * inp_time, ggml_tensor * inp_seen, int n_text, int width, int height, int n_passes);
    ggml_tensor * join(ggml_tensor * x, ggml_tensor * skip, ggml_tensor * seen, const std::string & name) const;
    ggml_tensor * norm(ggml_tensor * x, const std::string & name, float eps) const;
    ggml_tensor * layer_norm(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * linear(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * resnet(ggml_tensor * x, ggml_tensor * time, const std::string & name) const;
    ggml_tensor * transformer(ggml_tensor * x, ggml_tensor * text, const std::string & name) const;
};

struct mtmd_graph_relay_vsr : mtmd_gen_image_graph {
    static constexpr int n_past = 3; // frames before that the network still reads

    const mtmd_model & model;
    mtmd_gen_image_history * history; // keys and values of other frames
    int w, h;     // cells of the attention: 32 x 32 pixels of the large picture in the network, 16 x 16 in the decoder
    int scale_in; // decoder: pixels of the small picture along a cell, 8 or 4

    mtmd_graph_relay_vsr(const mtmd_model & model, const mtmd_gen_image_weights & weights, mtmd_gen_image_history * history, upscale_windows * windows, int w, int h, int scale_in) :
        mtmd_gen_image_graph(weights), model(model), history(history), w(w), h(h), scale_in(scale_in), windows(windows) {}

    // "inp_latent" [values, cells], "inp_small" [2 w, 2 h, values], "inp_time" to "out" [values, cells]. keeps: a clip, later frames read this one
    // n_runs: 2 for the same frame of two runs of a clip at once, each on its lane. The inputs and the output of the second end in _1
    ggml_cgraph * build_network(int i_frame, bool keeps, int n_runs = 1);
    // slot 0 or 1: a keyframe, "inp_latent" [48, cells]. -1: a frame, "inp_pixels" [width, height, 3] to "out" [768, cells]; follows: not the first one behind a keyframe
    ggml_cgraph * build_decoder(int slot, int slot_start, int slot_end, bool follows, int n_runs = 1);

    // both: "inp_q_pos_*", "inp_k_pos_*", and from the tiles "inp_cells", "inp_order", "inp_reads" and, unless every cell reads all, "inp_mask"
    upscale_windows * windows;
    static std::vector<int32_t> places(int w, int h, const std::vector<int> & times, int axis);
    static std::vector<int> times_of(int i_frame); // of the planes that the network reads
    static std::vector<upscale_plane> planes_of_network(int n) { return std::vector<upscale_plane>(n, { 22, 40, true }); }
    static std::vector<upscale_plane> planes_of_decoder(bool keyframe, bool follows) {
        std::vector<upscale_plane> res(keyframe ? 1 : 2, { 48, 48, false });
        res.resize(keyframe ? 1 : follows ? 4 : 3, { 24, 24, false });
        return res;
    }

private:
    std::string of; // behind the names of the inputs of this lane
    ggml_cgraph * of_each(int n_runs, const std::function<ggml_tensor * ()> & f);
    ggml_tensor * network(int i_frame, bool keeps);
    ggml_tensor * decoder(int slot, int slot_start, int slot_end, bool follows);
    ggml_tensor * in(ggml_type type, const std::string & name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) const { return input(type, (name + of).c_str(), ne0, ne1, ne2); }
    const upscale_tiling * tiles = nullptr;
    ggml_tensor * q_pos[3], * k_pos[3], * inp_cells, * inp_order, * inp_reads, * inp_mask;
    void set_inputs(const std::vector<upscale_plane> & planes);
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * rms(const std::string & name, ggml_tensor * x, float eps) const;
    ggml_tensor * kept(const std::string & name, int64_t n_values, int64_t n_cells) const;
    ggml_tensor * attend(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, int d_head, const int rope_dims[3]) const;
};

struct mtmd_graph_kandinsky_sr : mtmd_gen_image_graph {
    const mtmd_model & model;

    mtmd_graph_kandinsky_sr(const mtmd_model & model, const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights), model(model) {}

    // w x h tokens of 2 x 2 latent cells: "inp_latent" [64, tokens], row and column of the square before its channels, "inp_pos_0" and "inp_pos_1" the row and column of each token.
    // Gives [64, tokens], the channel before row and column. i_time: of the noise levels in its file
    // n_tiles: 2 for two tiles at once, each on its lane. The inputs and the output of the second end in _1
    ggml_cgraph * build_velocity(int w, int h, int i_time, int n_tiles = 1);
};

struct mtmd_graph_hat : mtmd_gen_image_graph {
    static constexpr int window = 16; // the sides of a tile are whole windows

    using mtmd_gen_image_graph::mtmd_gen_image_graph;

    struct places_t {
        std::vector<int32_t> reads[2], back[2], reads_wide, beside, beside_wide; // [1]: of the windows that are moved
        std::vector<float>   mask;
    };
    static places_t places_of(int w, int h);

    // "inp_image" [w, h, 3] from 0 to 1 and the places to a tile 2 or 4 times as large. n_tiles: 2 for two at once, each on its lane. The inputs and the output of the second end in _1
    ggml_cgraph * build(int w, int h, int n_tiles = 1);

private:
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * normed(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * folded(const std::string & name, ggml_tensor * x) const;
};

struct mtmd_graph_seedvr2 : mtmd_gen_image_graph {
    static constexpr int d_head = 128, n_values = 132; // of a token: 2 x 2 cells with 16 noisy values, 16 of the picture and a mark each

    using mtmd_gen_image_graph::mtmd_gen_image_graph;

    // "inp_latent" [132, cells], "inp_time" [256] and the places of the plans (as they are, and moved) to the direction [64, cells].
    // n_runs: 2 for two runs of frames at once, each on its lane. The inputs and the output of the second end in _1
    ggml_cgraph * build(int64_t n_cells, const struct restore_windows plans[2], int n_runs = 1);
};

struct mtmd_graph_wan : mtmd_gen_image_graph {
    static constexpr int n_text = 512; // rows of text the model reads, zero behind the prompt

    const mtmd_model & model;

    mtmd_graph_wan(const mtmd_model & model, const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights), model(model) {}

    std::string net = "dit"; // which of its networks: "dit", or "dit_high" for the high noise levels

    bool split = false; // the heads lie on several cards: the norm over all of them is computed from the sum of their squares

    // passes of the video model at one noise level: "inp_latent" [values, tokens], "inp_text" [text width, n_text], "inp_time" (of the clip, of the given frame) and
    // "inp_pos_*" to "out", the velocity of all tokens. Inputs and output of the passes follow each other
    // n_given: tokens of a given first frame at the start of each pass, which are free of noise
    ggml_cgraph * build_velocity(int n_tokens, int n_given, int n_passes = 1);
};

// the video model MiniMax H3
struct mtmd_graph_h3 : mtmd_graph_rows {
    using mtmd_graph_rows::mtmd_graph_rows;

    // once for each prompt: "inp_text" [text width, n_tokens] to "out" [width, n_tokens]
    ggml_cgraph * build_text(int n_tokens);
    // passes at one noise level, each of n_text rows of build_text(), then in "inp_latent" the rows of given frames (free of noise), of the sound (its values first, zeros behind them) and of
    // the clip. "inp_time" and "inp_time_next": how much of the clip, the sound, the given frames and a given sound is there (0 to 1) at the start and the end of the step. "inp_pos" [rows, 4]:
    // time, row, column and 0, times mtmd_gen_image_h3_fine. "out": the velocity of all rows behind the text, of which the given ones mean nothing
    ggml_cgraph * build_velocity(int n_text, int n_given, int n_sound, int n_clip, int n_passes = 1);

private:
    struct turn_t { ggml_tensor * pos, * wait; }; // of the rows of a lane; 1 / speed of each value
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * normed(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * mlp(const std::string & name, ggml_tensor * x) const;
    std::array<ggml_tensor *, 3> heads(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * turned(ggml_tensor * x, const turn_t & t, int64_t from) const;
};

// the picture decoder of MiniMax H3. 7 latent frames give 28 frames, of which 17 are used and 5 more go over into those of the next ones
// shortcut: one GPU; give each GPU some of the tiles when it takes long
struct mtmd_graph_h3_vae : mtmd_graph_vae {
    static constexpr int d_head = 64;
    using mtmd_graph_vae::mtmd_graph_vae;

    int  n_channels()  const override;
    int  n_colors()    const override { return 3; }
    int  n_patch()     const override { return 1; }
    int  n_downscale() const override { return 16; }
    bool by_cells()    const override { return false; }
    ggml_cgraph * build_encode(int width, int height, int n_frames, bool first, int n_ahead = 0) override;
    // "inp_latent" and "inp_angle" of mtmd_gen_image_h3_angles() to 4 frames for each latent one, or to one: the decoder of the picture model, whose heads know no time
    ggml_cgraph * build_decode(int width, int height, int n_frames, bool first, int n_ahead = 0) override;
};

// the sound decoder of MiniMax H3 (BigVGAN): 800 values at 32000 a second for each latent step of a channel
struct mtmd_graph_h3_sound : mtmd_gen_image_graph {
    static constexpr int rate = 32000;
    using mtmd_gen_image_graph::mtmd_gen_image_graph;

    // "inp_latent" [32, n_steps] to "out" [800 * n_steps] in [-1, 1]
    ggml_cgraph * build(int n_steps);

protected:
    ggml_tensor * voice(ggml_tensor * x, const std::string & name, const std::vector<int> & rates) const; // [steps, channels in] to [steps * all rates, channels out]
    ggml_tensor * filtered(ggml_tensor * x, const char * filter, int stride) const;           // each channel by itself; the results of several filters take turns
    ggml_tensor * conv1d(ggml_tensor * x, const std::string & name, int dilation = 1) const; // x: [steps, channels], as many steps come out
    ggml_tensor * held(ggml_tensor * x, int n_before, int n_after) const;                     // the first and the last value again
    ggml_tensor * wave(ggml_tensor * x, const std::string & name) const;                      // at twice the rate, so that it makes no false tones
};

// the sound decoder of LTX: a small VAE makes the loudness of 64 tones, a first network of the kind above the sound at 16000 a second, and a second one what is missing at 48000
struct mtmd_graph_ltx_sound : mtmd_graph_h3_sound {
    static constexpr int rate = 48000;
    using mtmd_graph_h3_sound::mtmd_graph_h3_sound;

    // "inp_latent" [128, n_rows] to "out" [480 * (4 * n_rows - 3), 2] in [-1, 1]
    ggml_cgraph * build(int n_rows);

private:
    ggml_tensor * conv2d(ggml_tensor * x, const std::string & name) const; // x: [tones, times, channels], reads nothing that comes later
    ggml_tensor * even(ggml_tensor * x) const;                             // the values of each place divided by their size
    ggml_tensor * resnet(ggml_tensor * x, const std::string & name) const;
    ggml_tensor * tones(ggml_tensor * x) const;                            // of a sound: [64, times, 2]
};

// the music model ACE-Step 1.5
struct mtmd_graph_ace : mtmd_gen_image_graph {
    static constexpr int n_latent = 128;       // values of a row: two latent frames of 64
    static constexpr float rows_a_second = 12.5f;
    static constexpr int n_rows_most = 7500;   // the file has the latent of so much silence: 600 s
    static constexpr int window = 128;         // every second layer reads so many rows to each side

    const mtmd_model & model;

    mtmd_graph_ace(const mtmd_model & model, const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights), model(model) {}

    // once for each prompt: "inp_text" [what goes into the text model and what comes out of it, rows of the description and then of the lyrics], "inp_pos" and "inp_mask" of the lyrics to
    // "out" [width, text_rows()]
    ggml_cgraph * build_text(int n_text, int n_lyrics);
    static int text_rows(int n_tokens) { return n_tokens + 1; } // of both texts, and one for the voice
    // a step: "inp_latent" [n_latent, n_rows], "inp_text", "inp_time", "inp_pos_0" and "inp_mask" to "out", the velocity
    ggml_cgraph * build_velocity(int n_rows, int n_text);
    static std::vector<ggml_fp16_t> near_rows(int n, int window = mtmd_graph_ace::window); // the mask of a layer with a window

private:
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * normed(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * heads(const std::string & name, const char * proj, ggml_tensor * x) const;
    std::pair<ggml_tensor *, ggml_tensor *> keys(const std::string & name, ggml_tensor * from, ggml_tensor * pos) const;
    ggml_tensor * read(const std::string & name, ggml_tensor * x, ggml_tensor * k, ggml_tensor * v, ggml_tensor * pos, ggml_tensor * mask) const;
    ggml_tensor * attention(const std::string & name, ggml_tensor * x, ggml_tensor * from, ggml_tensor * pos, ggml_tensor * mask) const;
    ggml_tensor * mlp(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * encoder(const std::string & name, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * mask) const;
};

struct mtmd_graph_ace_sound : mtmd_graph_h3_sound {
    static constexpr int rate = 48000;
    static constexpr int dilations[3] = { 1, 3, 9 };
    using mtmd_graph_h3_sound::mtmd_graph_h3_sound;

    // "inp_latent" [64, n_frames] to "out" [n_per_frame() * n_frames, 2]
    ggml_cgraph * build(int n_frames);
    int n_per_frame() const;
    int n_around() const; // latent frames to each side that a value depends on: a part with so many more around it is exact

private:
    int n_blocks() const;
    int stride_of(int block) const;
    ggml_tensor * wave(ggml_tensor * x, const std::string & name) const;
    virtual ggml_tensor * before(ggml_tensor * x) { return x; } // the first convolution
};

// Stable Audio 3: music and sounds from a description
struct mtmd_graph_stable_audio : mtmd_gen_image_graph {
    static constexpr int rate = 44100, n_each = 4096; // values of a channel in a second and in a latent frame
    static constexpr int n_latent = 256, n_text = 256; // values of a latent frame, rows of the prompt that the network reads
    static constexpr int n_seconds_most = 384;        // the model learned no longer ones
    static constexpr int n_beyond = 6;                // seconds that are made behind the end and cut off, so that the sound does not end early

    const mtmd_model & model;

    mtmd_graph_stable_audio(const mtmd_model & model, const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights), model(model) {}

    static int seconds_of(int n_frames);             // n_frames: as for ACE-Step, rows_a_second of them. The model knows whole seconds
    static int latent_frames(int seconds);           // that are made for them
    static std::vector<float> levels(int n_steps);   // of the noise, without the last 0
    static std::vector<float> waves(float x);        // how the network reads the noise level, and the length as a part of n_seconds_most
    static std::vector<int32_t> tokens(const std::string & path, const std::string & prompt); // path: the file of the tokenizer

    // once for each prompt: "inp_tokens" and "inp_pos" to "out" [width of the text, n_text]
    ggml_cgraph * build_text(int n_tokens);
    // a step: "inp_latent" [n_latent, n_rows], "inp_text", waves() in "inp_time" and "inp_seconds", "inp_pos_0" of the rows of its own and of the sound to "out", the velocity
    ggml_cgraph * build_velocity(int n_rows);
    // "inp_latent" [n_latent, n_frames], "inp_pos" and near_rows() in "inp_mask" to "out" [n_each * n_frames, 2]
    ggml_cgraph * build_sound(int n_frames);
    int n_around() const; // latent frames to each side that a value of the sound depends on
    static std::vector<ggml_fp16_t> near_rows(int n_frames);

private:
    int n_sound_layers() const;
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * mlp(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * normed(const std::string & name, ggml_tensor * x, float eps) const;
    ggml_tensor * curved(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * heads(ggml_tensor * x, int i, int64_t n_embd) const; // the i-th part of the rows, a head behind the other
    ggml_tensor * turned(ggml_tensor * x, ggml_tensor * pos) const;
    ggml_tensor * difference(ggml_tensor * q, ggml_tensor * k, ggml_tensor * q2, ggml_tensor * k2, ggml_tensor * v, ggml_tensor * mask) const;
};

// TRELLIS.2: a 3D object from a picture. "top": the begin of the names of a network or decoder, there are several
struct mtmd_graph_trellis : mtmd_gen_image_graph {
    static constexpr int n_coarse = 16, n_coarse_values = 8; // a side of the latent of the first network, and its values
    static constexpr int n_latent = 32, n_seen_values = 1024; // values of a voxel in the latents of shape and colour, of a row of the encoded picture
    static constexpr int n_levels = 5;                       // of the decoders, each has voxels of half the size
    static constexpr float guided_from = 0.6f;               // below this noise level a step has no guidance

    explicit mtmd_graph_trellis(const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights) {}

    static std::vector<float> levels(int n_steps, float shift); // of the noise, with the last 0
    static std::vector<float> waves(float level);
    // of w x h patches behind n_front rows without a place, [64, 1, rows] each. by_longer: the longer side alone goes from -1 to 1
    static void eye_places(int w, int h, std::vector<float> & cos, std::vector<float> & sin, int n_front = 5, bool by_longer = false);
    static std::vector<float> for_decoder(std::vector<float> x, bool looks); // the latent of the shape or of the colours, which is spread evenly, as the decoder wants it
    // the velocity with guidance; rescale: how much of the spread of the result with the picture alone it gets back
    static std::vector<float> guided(const std::vector<float> & x, float t, const std::vector<float> & with, const std::vector<float> & without, float guidance, float rescale);
    static int level_values(int level);
    static ggml_tensor * attention_of(ggml_context * ctx0, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v); // [head, heads, rows]

    // "inp_patches" [3 * 16 * 16, w * h] (colour, row, column) and eye_places() to "out" [n_seen_values, 5 + w * h]
    // after: not the last layer, the rows after each of these many layers beside each other
    ggml_cgraph * build_eye(int w, int h, const std::vector<int> & after = {});
    // "inp_latent", "inp_seen" [n_seen_values, n_seen], waves() in "inp_time" and the places of the voxels in "inp_pos_0" to "inp_pos_2" to "out"
    // n_seen: rows of the picture, for each pass. Two passes: each on its lane with inputs of its own, those of the second end in _1, and so does what it gives, "out_1"
    // points: "inp_points" [width, n_rows] is added to the rows before the first layer
    ggml_cgraph * build_velocity(const std::string & top, int n_rows, const std::vector<int> & n_seen, bool points = false);
    // "inp_latent" [8, 16^3] and voxel_neighbours() of the grids of 16, 32 and 64 in "inp_near_0" to "inp_near_2" to "out": above 0 where the object is
    ggml_cgraph * build_structure();
    // one level: "inp_latent" and "inp_near" to "out": 8 values that say which halves exist (the decoder of the shape), the rows of these halves, and the row before. The last level gives the result
    ggml_cgraph * build_level(const std::string & top, int level, int64_t n_voxels, bool places_only);

protected:
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * normed(const std::string & name, ggml_tensor * x, float eps) const; // name empty: without weights
    ggml_tensor * attention(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const { return attention_of(ctx0, q, k, v); }
    ggml_tensor * around(const std::string & name, ggml_tensor * x, ggml_tensor * cells) const; // a 3 x 3 x 3 convolution over the voxels
};

// Idol: the Gaussians of the thing in a picture. Its first encoder is mtmd_graph_trellis::build_eye with 64 patches a side, the second one that of FLUX.2's pictures
struct mtmd_graph_idol : mtmd_graph_trellis {
    static constexpr int n_width = 1024;                                             // of a row in all of its networks
    static constexpr int n_rows = 8192, n_values = 16, n_camera = 5;                 // of the latent, and of the row behind it that tells how the picture was taken
    static constexpr int n_all_values = n_rows * n_values + n_camera;
    static constexpr int n_seen = 4101, n_seen_values = 1280, n_fine_values = 128;   // rows of the picture, and their values from each encoder
    static constexpr int n_each = 32, n_values_each = 15;                            // Gaussians of a point, and the values of one

    using mtmd_graph_trellis::mtmd_graph_trellis;

    static std::vector<float> row_waves(const std::vector<float> & places);   // of the rows of the latent, [n_width, places]
    static std::vector<float> point_waves(const std::vector<float> & points); // the same for the decoders
    static std::vector<float> level_waves(int side);                          // side: cells a side of the cube
    static std::vector<int> shares(const float * scores, int n, float at);    // how many of n points go to each of 8 parts; at: 0 to 1, where the first mark stands
    static struct splats_fork splats_of(const std::vector<float> & points, const std::vector<float> & made);

    // "inp_latent" [n_all_values], "inp_seen" [n_seen_values, n_seen], "inp_fine" [n_fine_values, n_seen] and waves() in "inp_time" to "out" [n_all_values]
    // Two passes: each on its lane with inputs of its own, those of the second end in _1, and it gives "out_1"
    ggml_cgraph * build_velocity(int n_passes);
    // "inp_points" [3, n], point_waves() in "inp_waves", level_waves() in "inp_level" and "inp_latent" [n_values, n_rows] to "out" [8, n]: a score for each part of a cell, x first
    ggml_cgraph * build_points(int n);
    // the same without a level to "out" [n_each * n_values_each, n]
    ggml_cgraph * build_splats(int n);

private:
    ggml_tensor * matrix(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * heads(ggml_tensor * y, int i) const;
    ggml_tensor * head_pairs(ggml_tensor * y, int i) const;
    ggml_tensor * of_one(const std::string & name, ggml_tensor * y, bool pairs) const;
    ggml_tensor * mlp(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * layer(const std::string & turns, const std::string & name, ggml_tensor * x, ggml_tensor * mod) const;
    ggml_tensor * reads(const std::string & name, ggml_tensor * x, ggml_tensor * latent) const;
    ggml_tensor * point_rows(const std::string & top, int n) const;
};

// VecShape: a coarse mesh of the thing in a picture, the place inside and outside of it as a field that is asked point by point. Direct3D makes it finer
struct mtmd_graph_vecshape : mtmd_graph_trellis {
    static constexpr int n_side = 518, n_patch_side = 14, n_patches = (n_side / n_patch_side) * (n_side / n_patch_side); // of the picture
    static constexpr int n_seen = 1 + n_patches, n_seen_width = 1024;
    static constexpr int n_rows = 4096, n_values = 64;             // of the latent
    static constexpr int n_point_values = 51;

    using mtmd_graph_trellis::mtmd_graph_trellis;

    static std::vector<float> time_waves(float t, int width); // t: 0 noise to 1. width: of the network
    static std::vector<float> point_waves(const std::array<float, 3> * points, size_t n); // [n_point_values, n]
    // the values of a head lie together over all of `parts`: part i, [head, heads, rows]
    static ggml_tensor * head_first(ggml_context * ctx0, const std::vector<ggml_tensor *> & parts, int n_heads, int i, int n_parts);
    ggml_tensor * experts(const std::string & name, ggml_tensor * x, std::vector<ggml_tensor *> & stops) const; // in place of the two layers ff of a block. stops: what stands before each product whose start waits for the card

    // "inp_patches" [3 * n_patch_side^2, n_patches] to "out" [n_seen_width, n_seen]
    ggml_cgraph * build_seen();
    // "inp_latent" [n_values, n_rows], "inp_seen" [n_seen_width, n_seen] and time_waves() in "inp_time" to "out", which goes from the result to the noise. n_seen: rows of the picture for each pass
    // Two passes: each on its lane with inputs of its own, those of the second end in _1, and it gives "out_1"
    ggml_cgraph * build_velocity(const std::vector<int> & n_seen);
    // "inp_latent" to "out" [width, n_rows]
    ggml_cgraph * build_rows();
    // "inp_rows", what build_rows() gave, and point_waves() in "inp_waves" to "out" [n], above 0 on one side of the surface. n_tiles: 2 on two GPUs, the second with names that end in _1
    ggml_cgraph * build_field(int n, int n_tiles);
};

// Direct3D: makes a mesh finer. Space is divided into blocks of 8^3 voxels, those that the mesh touches are the rows of a network, which reads the picture and makes the distance to the surface in each voxel
struct mtmd_graph_direct3d : mtmd_graph_trellis {
    static constexpr int n_block = 8, n_cells = n_block * n_block * n_block; // voxels of a block
    static constexpr int n_width = 1536, n_seen_width = 5120;                // of a row, and of one of the picture
    static constexpr int n_most = 180000;                                    // blocks that the network learned to do with

    using mtmd_graph_trellis::mtmd_graph_trellis;

    // the rows of a window stand together: row i of the sorted ones is order[i], back is the other way
    struct windows { std::vector<int32_t> order, back; std::vector<int> sizes; };
    static windows windows_of(const std::vector<std::array<int32_t, 3>> & blocks, int side, int moved); // side, moved: in blocks
    static std::vector<float> time_waves(float t);  // t: 0 noise to 1

    // "inp_latent" [n_cells * values, n], "inp_seen" [n_seen_width, n_seen], time_waves() in "inp_time", the places of the blocks in "inp_pos_0" to "inp_pos_2" and of the windows of either half of the
    // heads "inp_order_0", "inp_back_0", .._1 to "out", the values without noise. n_seen: rows of the picture for each pass
    // Two passes: each on its lane with inputs of its own, those of the second end in _1, and it gives "out_1"
    ggml_cgraph * build_clean(const std::string & top, int n, const std::vector<int> (& sizes)[2], const std::vector<int> & n_seen);
};

// FLiTo: the Gaussians of the thing in a picture, with colours that change with the direction one looks from. One step of its network makes the latent
struct mtmd_graph_flito : mtmd_graph_trellis {
    static constexpr int n_side = 518, n_patch_side = 14, n_patch_values = 4;                           // of the picture: a side and one of a patch in pixels, red, green, blue and alpha
    static constexpr int n_patches = (n_side / n_patch_side) * (n_side / n_patch_side), n_front = 5;    // rows of the picture, and those of the encoder in front of them
    static constexpr int n_rows = 8192, n_values = 32;                                                  // of the latent
    static constexpr int n_seen_rows = n_front + n_patches, n_seen_width = 5120;
    static constexpr int n_each = 64, n_shape_values = 10, n_colour_values = 49;                        // Gaussians of a cell, and the values of one
    static constexpr int n_grid = 64;                                                                   // cells a side, the thing lies in -1 to 1

    using mtmd_graph_trellis::mtmd_graph_trellis;

    // cells that see each other stand together in a window. Windows of about the same size make a piece and are filled up to its largest one
    struct windows {
        struct piece { int n_most, n_windows; };
        std::vector<piece>   pieces;
        std::vector<int32_t> reads;     // the rows of all windows, n where there is none
        std::vector<float>   mask;      // 0, or far below 0 where there is none
        std::vector<int32_t> back;      // where each row went
    };
    static windows windows_of(const std::vector<float> & places, float moved); // places: [n][3], moved: in windows

    static std::vector<float> place_waves(const std::vector<float> & places, int n_speeds, float fastest); // [n][3 + 6 * n_speeds]. fastest: the logarithm to 2
    static std::vector<float> coarse_waves();                                                              // of the 16^3 cells that the first decoder fills
    static std::vector<float> time_waves(float from, float to);                                            // of the step: its begin, its end and its length
    static struct splats_fork splats_of(const std::vector<float> & places, const std::vector<float> & made);

    // "inp_patches" [n_patch_values * 14 * 14, n_patches] to "out" [n_seen_width, n_seen_rows]
    ggml_cgraph * build_seen();
    // "inp_latent" [n_values, n_rows], "inp_seen" and time_waves() in "inp_time" to "out" [n_values, n_rows]
    ggml_cgraph * build_velocity();
    // "inp_latent" and coarse_waves() in "inp_waves" to "out" [n_coarse_values, 16^3], the latent of mtmd_graph_trellis::build_structure, z first
    ggml_cgraph * build_coarse();
    // "inp_latent", place_waves() in "inp_waves", and the windows of even and odd layers in "inp_reads_0", "inp_mask_0", "inp_back_0", .._1 to "out" [n_each * (n_shape_values + n_colour_values), n]
    ggml_cgraph * build_splats(int n, const windows (& w)[2]);

private:
    struct window_inputs { const windows * w = nullptr; ggml_tensor * reads = nullptr, * mask = nullptr, * back = nullptr; };
    ggml_tensor * of_one(const std::string & name, ggml_tensor * x, float eps) const;
    ggml_tensor * part(ggml_tensor * x, int64_t width, int i) const;        // the i-th piece of all rows
    ggml_tensor * heads(ggml_tensor * x, int64_t n_head) const;
    ggml_tensor * mlp(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * ended(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * layer(const std::string & name, ggml_tensor * x, ggml_tensor * latent, const window_inputs * windows) const; // windows: of its two attentions, or all rows see each other
    ggml_tensor * in_windows(const std::string & name, ggml_tensor * qkv, const window_inputs & in) const;
};

// MoGe-3: how far each pixel of a picture is
struct mtmd_graph_moge : mtmd_graph_trellis {
    static constexpr int n_patch_side = 14, n_rows_most = 3600;  // about this many patches is a picture cut into
    static constexpr int n_levels = 5, n_seen_width = 1024;      // maps of 1, 2, 4, 8 and 16 pixels for a side of a patch, and as many levels of voxels

    using mtmd_graph_trellis::mtmd_graph_trellis;

    struct sizes { int w, h; };                                  // in patches
    static sizes size_of(int w, int h);
    static std::vector<float> plane(int w, int h, double aspect); // [2][h][w]: where the pixels lie, the corners are 1 from the middle

    // the pixels as voxels, their third side is 256 times the logarithm of the distance. Two by two by two are one of the next level
    struct voxel_levels {
        struct level {
            int n = 0;
            std::vector<int32_t> reads;  // [n][27], as voxel_neighbours() has them
            std::vector<int32_t> above;  // [n]: the row in the next level; in the last one the row of the picture
            std::vector<int32_t> below;  // [8][n of the next level]: the rows here that are in it, n where there is none
            std::vector<float>   part;   // [n of the next level]: 1 / so many are in it
        } levels[n_levels];
    };
    static voxel_levels levels_of(const std::vector<float> & logs, int w, int h);

    // "inp_patches" [3 * 14 * 14, w * h] and plane() of each level in "inp_plane_0" to "inp_plane_4" to "out": the maps x / z, y / z, log z, the three of the normals and the one that says where a
    // surface is, each [16 * w, 16 * h], then the rows of the picture [n_seen_width, w * h] and the logarithm of the scale of all
    ggml_cgraph * build_maps(sizes s);
    // "inp_points" [3, pixels], "inp_seen" [n_seen_width + 2, n_seen], rows with their places, and voxel_levels in "inp_near_i", "inp_above_i", "inp_below_i", "inp_part_i" to "out" [1, pixels]: to add to log z
    ggml_cgraph * build_exact(const voxel_levels & v, int n_seen);

private:
    ggml_tensor * edged(const std::string & name, ggml_tensor * x) const;
    std::vector<ggml_tensor *> grown(const std::string & top, const std::vector<ggml_tensor *> & in) const;
};

// Grog3D: the mesh of a scene from pictures of it. VGGT-Omega sees how far each pixel is and where the cameras stood, then networks like those of TRELLIS.2 read the points in each cell
struct mtmd_graph_grog3d : mtmd_graph_trellis {
    static constexpr int n_high = 512, n_patch_side = 16, n_front = 17; // of a picture, and its rows that belong to no patch
    static constexpr int n_width = 1024, n_camera = 2 * n_width, n_pose = 9; // of a row, of what the network says about a camera, and of its place
    static constexpr int n_each = 4;                                    // pixels of the maps for a side of a patch

    using mtmd_graph_trellis::mtmd_graph_trellis;

    static int patches_across(int w, int h);
    static std::vector<float> map_waves(int w, int h, double aspect, int n_values); // [n_values][h][w]

    // "inp_patches_i" [3 * 16 * 16, w * h] of each picture, eye_places() in "inp_eye_cos" and "inp_eye_sin", the same with n_front rows by the longer side in "inp_cos" and "inp_sin", map_waves() in
    // "inp_waves_0" to "inp_waves_4" to "out", for each picture: the logarithm of the distances, then how sure they are, each [4 * w, 4 * h, 16], n_camera values and n_pose
    ggml_cgraph * build_distances(int w, int h, int n_pictures);
    // "inp_rows" [31, n_most * n_cells], "inp_cells" [99, n_cells] and "inp_mask" [n_most, 1, 1, n_cells], 0 or far below it where no point is, to "out" [width of the network top, n_cells]
    ggml_cgraph * build_points(const std::string & top, int n_most, int n_cells);
    // "inp_camera" [n_camera, n_pictures] to "out" [n_seen_values, n_pictures], to be added to the rows of a picture
    ggml_cgraph * build_cameras(const std::string & top, int n_pictures);

private:
    ggml_tensor * layer(const std::string & name, ggml_tensor * x, ggml_tensor * cos, ggml_tensor * sin) const; // no cos: nothing turns
    ggml_tensor * smooth(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * matrix(const std::string & name, ggml_tensor * x) const { return ggml_mul_mat(ctx0, weight(name + ".weight"), x); }
};

// SkinTokens: bones for a mesh, written by a text model that has rows for the points of the mesh in front of its words
struct mtmd_graph_skintokens : mtmd_graph_trellis {
    static constexpr int n_wave = 54, n_front = 512, n_beside = 384, n_latent = 512; // values of a point, rows for the text, rows for the skin and their values

    using mtmd_graph_trellis::mtmd_graph_trellis;

    // point_waves() of n_front points in "inp_ask", of n_points in "inp_points", with phases of n_beside points in "inp_skin_ask", of all in "inp_skin_points" to "out": the rows for the text, then those for the skin
    ggml_cgraph * build_mesh(int n_points);
    // "inp_front" [width, n_rows_front] and behind it "inp_words", for each row its place in the text "inp_pos", where it is kept "inp_cells", and which of the kept rows it reads, 0 or -inf, "inp_mask" [n_cells, rows]
    // to "out" [words, n_out]: what comes behind the last n_out rows
    ggml_cgraph * build_text(mtmd_gen_image_history & history, int n_rows_front, int n_words, int n_out, int n_cells);
    // "inp_code" [5, 4], "inp_beside" [n_latent, n_beside] and point_waves() with phases of "inp_corners" to "out" [n_corners]: from 0 to 1
    ggml_cgraph * build_skin(int n_corners);

protected:
    ggml_tensor * block(const std::string & name, ggml_tensor * x, ggml_tensor * from) const; // from: read these rows, else its own
};

// UniRig: the same with an older text model, and the skin made by a network of its own
struct mtmd_graph_unirig : mtmd_graph_skintokens {
    static constexpr int n_ask = 1024, n_points = 32768, n_piece = 1024, n_bone_wave = 39, n_skin = 768; // rows of the mesh, points for the skin, those that read each other, values of a joint and of a row for the skin

    using mtmd_graph_skintokens::mtmd_graph_skintokens;

    // point_waves() of n_ask points in "inp_ask", of n_points in "inp_points" to "out": the rows in front of the words
    ggml_cgraph * build_front(int n_points);
    ggml_cgraph * build_words(mtmd_gen_image_history & history, int n_rows_front, int n_words, int n_out, int n_cells); // as build_text
    // the same of other points, where each joint is in "inp_bones" [n_bone_wave, n_bones], the points as they are in "inp_values" [9, n_points], who lies around them in "inp_cubes_3" and "inp_cubes_5",
    // four curves through them in "inp_order_0" and the way back in "inp_back_0" to "out" [n_skin, n_points + n_bones]
    ggml_cgraph * build_skin_rows(int n_points, int n_bones);
    // some of these rows in "inp_rows", "inp_bones", and a first guess [1, n_bones * n_points] in "inp_guess" to "out" [n_bones, n_points]
    ggml_cgraph * build_skin(int n_points, int n_bones);

private:
    ggml_tensor * read_mesh(const std::string & top, int n_points) const;
    ggml_tensor * ask(const std::string & name, ggml_tensor * x, ggml_tensor * rows) const;
};

// GEM-X: how a person in a clip moves. One network finds them in a frame, one their points, one makes of the points of many frames a motion of the whole body
struct mtmd_graph_gemx : mtmd_graph_trellis {
    using mtmd_graph_trellis::mtmd_graph_trellis;

    // the tables of the files, one behind the other, as names gives them
    ggml_cgraph * build_tables(const std::vector<std::string> & names);
    // body_motion::finder_input() in "inp_picture" to "out" as body_motion::people() reads it. steps: [5, n], what to do and with which results, last: those that count
    ggml_cgraph * build_finder(const std::vector<float> & steps, const std::vector<float> & last);
    // body_motion::add_patches() of n pictures in "inp_patches" to "out" [points, cells * n]
    ggml_cgraph * build_points(int n);
    // body_motion::seen of n frames in "inp_xy", "inp_there", "inp_camera", "inp_known" and "inp_pos" to "out" [n_out, n], before its tables
    ggml_cgraph * build_motion(int n);

private:
    ggml_tensor * two(const std::string & name, ggml_tensor * x, int how) const; // two matrices, between them how: 0 gelu, 1 silu
};

// AnimateAnyMesh: where the points of a mesh go as a sentence says
struct mtmd_graph_aam : mtmd_graph_trellis {
    static constexpr int n_width = 256; // values of a point

    using mtmd_graph_trellis::mtmd_graph_trellis;

    ggml_cgraph * build_points(int n);            // waves of the places in "inp_points", who is no neighbour in "inp_mask" [n, n] to "out" [n_width, n]
    ggml_cgraph * build_still(int n, int n_some); // these in "inp_points", which of them in "inp_some" to "out" [32, n_some]: what the mesh looks like
    ggml_cgraph * build_flow(int n_some);         // this, evenly spread, in "inp_still", "inp_moving" [32, n_some], "inp_time", "inp_text" [width, 77] to "out" [32, n_some, 2]: with the sentence, without it
    ggml_cgraph * build_ways(int n, int n_some);  // "inp_still", "inp_moving" and "inp_points" to "out" [3 * 16, n]: how far each point is from its place in each frame

private:
    ggml_tensor * matrix(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * gated(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * ask(const std::string & name, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask) const;
};

// HY-Motion: the motion of a person from a sentence
struct mtmd_graph_hymotion : mtmd_graph_trellis {
    using mtmd_graph_trellis::mtmd_graph_trellis;

    // "inp_motion" [values, n], the sentence in "inp_text" [width, n_text] and "inp_whole", waves of the time in "inp_time" and "inp_time_text", "inp_mask" and "inp_pos" of all rows
    // to "out" [values, n, 2]: where each value goes without the sentence, and with it
    ggml_cgraph * build(int n, int n_text);

private:
    ggml_tensor * attend(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask) const;
    ggml_tensor * mlp(const std::string & name, ggml_tensor * x, bool silu) const;
};

// Kandinsky3D: a mesh from a picture, a coarse one and then a finer one around it. Rows that stand at places in space become voxels near the surface, and these a field that is asked at their corners
struct mtmd_graph_kandinsky3d : mtmd_graph_trellis {
    static constexpr int n_seen_width = 1280, n_values_low = 32, n_values_fine = 128, n_rows_fine = 32768; // of a row of the picture, of the latents, and places of the finer one
    static constexpr int n_place_values = 57, n_corner_values = 69, n_offset_values = 39, n_near = 32; // of a place, of a corner, of the way from it to a voxel, and voxels that a corner reads
    static constexpr int n_levels = 4, n_orders = 4; // of the voxels, and curves through them
    static constexpr int64_t rows_seen(int n_side) { return (int64_t) n_side * n_side / 2; } // a voxel reads as many others before it on the curve and behind it: 2048 in the coarse round, 8192 in the fine one
    static constexpr int n_blocks(int level) { return level == 0 ? 0 : level == 3 ? 2 : 4; }

    using mtmd_graph_trellis::mtmd_graph_trellis;

    static std::vector<float> time_waves(float t); // t: 1 noise to 0
    static std::vector<float> place_waves(const std::vector<std::array<float, 3>> & places, int n_waves, float fastest); // [3 + 6 * n_waves, places]
    static std::vector<std::array<int32_t, 3>> lattice(); // the places of the coarse network, in 16th parts
    static std::vector<float> offset_table();             // [n_offset_values, corner_reach()]

    // "inp_latent" [values, n_rows], "inp_seen" [n_seen_width, n_seen], time_waves() in "inp_time", the places of the rows in "inp_pos_0" to "inp_pos_2" and of the patches in "inp_at_0" and "inp_at_1" to "out".
    // n_seen: rows of the picture for each pass. Two passes: each on its lane with inputs of its own, those of the second end in _1, and it gives "out_1". n_side: patches a side of the picture
    ggml_cgraph * build_velocity(const std::string & top, int n_rows, const std::vector<int> & n_seen, int n_side);
    // "inp_latent" and place_waves() of its places in "inp_waves" to "out" [width, n_rows]
    ggml_cgraph * build_rows(const std::string & top, int n_rows);
    // these rows in "inp_rows" and place_waves() of n voxels in "inp_waves" to "out" [1, n], above 0 where the surface is near. n_tiles: 2 on two GPUs, the second with names that end in _1
    ggml_cgraph * build_taken(const std::string & top, int n_rows, int n, int n_tiles);
    // the same for the voxels that are taken, their places in "inp_pos_0" to "inp_pos_2", their orders along the curves in "inp_order_0" to "inp_order_3" and the ways back in "inp_back_0" to "inp_back_3"
    // to "out" [8 + values of level 0, n]: which halves exist, above 0, and the rows
    ggml_cgraph * build_voxels(const std::string & top, int n_rows, int n, int n_side);
    // "inp_rows" of n_before voxels and "inp_which" [n], 8 * row + half, to "out": the rows of these halves
    ggml_cgraph * build_halves(const std::string & top, int level, int n_before, int n, int n_tiles);
    // "inp_latent" [values of the level, n] and voxel_neighbours() in "inp_near" to "out" like build_voxels(), the last level without the halves
    ggml_cgraph * build_level(const std::string & top, int level, int64_t n);
    // "inp_rows" of n_voxels, for each of n corners corner_voxels() in "inp_near" and "inp_which", "inp_there" 0 or -1e9, offset_table() in "inp_table" and place_waves() in "inp_waves" to "out" [1, n]
    ggml_cgraph * build_field(const std::string & top, int n_voxels, int n, int n_tiles);

private:
    ggml_tensor * part(const std::string & name, ggml_tensor * x, int64_t from, int64_t n_out) const;
    ggml_tensor * all(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * one_plus(ggml_tensor * x) const;
    ggml_tensor * scaled(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * added(const std::string & name, ggml_tensor * x, ggml_tensor * y) const;
    ggml_tensor * shifted(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * heads(ggml_tensor * y, const std::string & scale, float strength) const;
    ggml_tensor * padded(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const;
    ggml_tensor * turned(ggml_tensor * x, const std::vector<ggml_tensor *> & pos, float base, float scale = 1.0f) const;
    ggml_tensor * mlp(const std::string & in, const std::string & out, ggml_tensor * x) const;
    ggml_tensor * reads(const std::string & name, ggml_tensor * x, ggml_tensor * rows) const;
    ggml_tensor * with_halves(const std::string & top, int level, ggml_tensor * x) const;
    void          block(const std::string & name, ggml_tensor *& x, ggml_tensor *& seen, ggml_tensor * time, const std::vector<ggml_tensor *> & pos, const std::vector<ggml_tensor *> & pos_seen, float base, float scale_seen) const;
};

// its colours: CogView4 with the picture of the thing before the sheet of six views, mtmd_graph_flux_vae is its encoder and decoder
struct mtmd_graph_kandinsky3d_colours : mtmd_graph_trellis {
    static constexpr int n_view = 512, n_wide = 64, n_steps = 20;       // pixels a side of a view, patches in a row of the sheet
    static constexpr int n_text = 16, n_seen = 1024, n_sheet = 6144;    // rows of the text, of the picture and of the sheet
    static constexpr int n_values = 128, n_read = 256, n_head = 128;    // of a patch: what is made, and what is read with the places and turns of the surface
    static constexpr float n_shift = 3.9242346f;                        // 0.75 * sqrt(n_sheet / 256) + 0.25

    using mtmd_graph_trellis::mtmd_graph_trellis;

    static std::vector<float> levels(int n_steps); // of the noise, with the last 0
    static float time_of(int step, int n_steps);   // 1000 to 1
    static void places(std::vector<int32_t> & rows, std::vector<int32_t> & columns); // of all rows, those of the text first

    // "inp_latent" [n_read, n_sheet], "inp_seen" [n_read, n_seen], time_of() in "inp_time", "inp_sizes" [6] and places() in "inp_rows" and "inp_columns" to "out" [n_values, n_sheet]
    // Two passes: each on its lane with inputs of its own, those of the second end in _1, and it gives "out_1"
    ggml_cgraph * build_velocity(int n_passes);
};

// the colours of Hunyuan3D 2.1: Stable Diffusion 2.1 for twelve pictures that read each other, six views as colours and then as metal and roughness. mtmd_graph_flux_vae is its encoder and decoder
struct mtmd_graph_hunyuan3d_colours : mtmd_graph_trellis {
    static constexpr int n_view = 512, n_views = 6, n_steps = 15;                            // pixels a side of a view
    static constexpr int n_values = 4, n_cells = 64, n_rows = 2 * n_views * n_cells * n_cells; // of the latent: values of a cell, cells a side of a picture, cells of all pictures
    static constexpr int n_places = n_views * (64 * 64 + 32 * 32 + 16 * 16 + 8 * 8);         // cells of the views at the four levels of the network
    static constexpr int n_head = 64, n_text_width = 1024;
    static constexpr int n_kept = 5 * 64 * 64 * 320 + 5 * 32 * 32 * 640 + 5 * 16 * 16 * 1280 + 8 * 8 * 1280; // what the sixteen blocks keep of the picture of the thing
    static constexpr int n_eye_whole = 256, n_eye_side = 224, n_eye_patch = 14, n_seen = 1 + 16 * 16, n_eye_width = 1536; // of DINOv2 giant: pixels a side, without the border, of a patch; its rows
    static constexpr float n_ball = 1.15f, n_frame = 1.2f;                                   // across: a ball around the thing, and the picture

    // a place before mesh_cameras_low, and the turn of a surface there, as the network knows them: x, minus y, z of a thing that looks along minus y, from 0 to 1
    static void shown(const float * p, float * to) { to[0] = 0.5f + p[1] * n_frame / n_ball; to[1] = 0.5f - p[0] * n_frame / n_ball; to[2] = 0.5f + p[2] * n_frame / n_ball; }
    static void shown_turn(float * n) { const float x = n[0]; n[0] = 0.5f + 0.5f * n[1]; n[1] = 0.5f - 0.5f * x; n[2] = 0.5f + 0.5f * n[2]; }

    using mtmd_graph_trellis::mtmd_graph_trellis;

    static std::vector<double> noises(int n_steps); // noise for each part of the picture, with the last 0
    static float time_of(int step, int n_steps);    // 999 to 0
    static std::vector<float> eye_places(const std::vector<float> & table, int n_side); // the learned places of the patches for fewer of them
    static std::vector<int32_t> voxels_of(const std::vector<float> & places, int axis);
    struct steps {
        std::vector<double> noises;
        std::vector<float> start = {}, seen = {}, before = {}; // where the last step began, and the pictures that the network saw in it and in the one before
        void go(int i, const std::vector<float> & made, std::vector<float> & x);
    };

    // "inp_patches" [3 * n_eye_patch^2, n_seen - 1] to "out" [n_eye_width, n_seen]
    ggml_cgraph * build_eye();
    // "inp_latent" [n_values, cells] of the picture of the thing and 0 in "inp_time" to "out" [n_kept]
    ggml_cgraph * build_kept();
    // "inp_latent" [3 * n_values, n_rows]: what is made, then the turns and the places of the surface; time_of() in "inp_time", voxels_of() in "inp_pos_0" to "inp_pos_2", and for a pass with the picture
    // what build_kept() gave in "inp_kept" and what build_eye() gave in "inp_seen", to "out" [n_values, n_rows]. Two passes: each on its lane with inputs of its own, those of the second end in _1, and it gives "out_1"
    ggml_cgraph * build_velocity(const std::vector<bool> & passes);

private:
    struct state {
        ggml_tensor * text = nullptr, * rows = nullptr, * inp_kept = nullptr, * inp_pos[3] = {};
        std::vector<ggml_tensor *> kept;
        int64_t at_kept = 0;
    };
    ggml_tensor * projected(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * group_normed(const std::string & name, ggml_tensor * x, float eps) const;
    ggml_tensor * resnet(const std::string & name, ggml_tensor * x, ggml_tensor * time) const;
    ggml_tensor * heads(ggml_tensor * x) const;
    ggml_tensor * asked(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const;
    ggml_tensor * block(const std::string & name, ggml_tensor * x, state & s) const;
    ggml_tensor * transformer(const std::string & name, ggml_tensor * x, state & s) const;
    ggml_tensor * network(const std::string & top, ggml_tensor * x, ggml_tensor * time, state & s) const;
};

// BiRefNet-V2: the mask of the thing in a picture
struct mtmd_graph_birefnet : mtmd_gen_image_graph {
    static constexpr int n_side = 1024, n_patches = 64; // of the picture that it sees, in pixels and in patches of its encoder

    explicit mtmd_graph_birefnet(const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights) {}

    struct inputs_t { std::map<std::string, std::vector<float>> values; std::map<std::string, std::vector<int32_t>> places; }; // by name
    static inputs_t inputs_of(const std::vector<float> & image); // [3][n_side][n_side], normed as for the encoder of the 3D objects
    static std::vector<float> patches_of(const std::vector<float> & image, int side);

    // to "out" [1, n_side * n_side], 0 = background to 1
    ggml_cgraph * build();

protected:
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * normed(const std::string & name, ggml_tensor * x, float eps) const;
    ggml_tensor * sized(ggml_tensor * x, int from, int to) const;
    // a convolution over side x side cells that keeps the size. apart: how far apart the cells are that a kernel reads, small: scales what it reads and is taken back behind it
    ggml_tensor * folded(const std::string & name, ggml_tensor * x, int side, int apart = 1, float scale = 1.0f) const;
    void          see(ggml_tensor * seen[4]);
    ggml_tensor * squeezed(ggml_tensor * x) const;
    ggml_tensor * picture(int level, int side) const;
    ggml_tensor * let_through(int level, int side, ggml_tensor * known, ggml_tensor * x) const;
    ggml_tensor * block(int level, int side, ggml_tensor * x) const;
};

// the first BiRefNet, the same with a Swin network that sees
struct mtmd_graph_birefnet_1 : mtmd_gen_image_graph {
    static constexpr int n_side = 1024; // of the picture that it sees

    explicit mtmd_graph_birefnet_1(const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights) {}

    struct inputs_t { std::map<std::string, std::vector<float>> values; std::map<std::string, std::vector<int32_t>> places; }; // by name
    static inputs_t inputs_of(const std::vector<float> & image); // [3][n_side][n_side], normed as for the encoder of the 3D objects

    // to "out" [n_side, n_side], 0 = background to 1
    ggml_cgraph * build();

protected:
    std::map<std::string, ggml_tensor *> read; // inputs that several operations read
    ggml_tensor * given(ggml_type type, const std::string & name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1);
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * normed(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * folded(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * evened(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * sized(ggml_tensor * x, int64_t side) const;
    ggml_tensor * layer(const std::string & name, ggml_tensor * x, int side, int n_head, bool moved);
    void          see(ggml_tensor * image, ggml_tensor * seen[4]);
    ggml_tensor * bent(const std::string & name, ggml_tensor * x);
    ggml_tensor * block(const std::string & name, ggml_tensor * x);
};

// MAGI 2: clips with sound
struct mtmd_graph_magi : mtmd_gen_image_graph {
    static constexpr double fps = 12.5;    // shortcut: it knows 25 frames a second too, with twice the rows
    static constexpr int n_latent = 48, n_sound_values = 64; // values of a row of the clip and of the sound
    static constexpr int n_streams = 4, n_time = 64;         // of a row; its values that tell the noise level
    static constexpr float shift_clip = 7.0f, shift_sound = 3.0f; // of their noise levels

    const mtmd_model & model;

    mtmd_graph_magi(const mtmd_model & model, const mtmd_gen_image_weights & weights) : mtmd_gen_image_graph(weights), model(model) {}

    static int latent_frames(int n_frames);
    static int sound_rows(int n_latent);
    static float level_shifted(float level, float from, float to); // a noise level of one shift, as another one has it at the same step
    static std::vector<float> waves(const std::vector<float> & levels); // n_time values of each
    struct places_t { std::vector<float> cos, sin; }; // of all rows, 48 each: the first 96 values of a head turn
    static places_t places(int n_latent, int rows, int cols, int n_sound, int n_text);

    // "inp_latent" [n_latent, n_clip], "inp_sound" [n_sound_values, n_sound], "inp_text", waves() of the clip, the sound and 0 in "inp_time", places() in "inp_cos" and "inp_sin" to "out":
    // the velocity of the sound, behind it that of the clip. Only the layers [from, to): from > 0 reads all rows from "inp_rows" and no text, to < all gives them
    int from = 0, to = 0; // to 0: all
    // With lanes the cards share a layer: each has the experts of some heads, for all rows, and does the rest for its own rows with all other weights
    std::vector<ggml_tensor *> here; // of each lane, [n_streams * n_embd, its rows]: a layer reads them there and writes them again, instead of "inp_rows" and "out"
    static int first_head(size_t card, size_t n_cards, int n_heads); // of this card; the next one's is behind its last
    ggml_cgraph * build_velocity(int n_clip, int n_sound, int n_text);

private:
    using parts_t = std::vector<ggml_tensor *>; // of each lane, its rows
    std::array<int, 3> n_all = {}, n_of = {}; // rows of the clip, the sound and the text, all and those of the lane that is built. The first and the last layers have weights for each kind
    void each(const std::function<void(size_t j)> & f); // on each lane
    ggml_tensor * joined(const parts_t & x, int dim) const;
    parts_t exchanged(const std::vector<parts_t> & x, int dim); // x: [reads][writes], what each lane reads of all
    ggml_tensor * first_rows() const;
    ggml_tensor * heads(const std::string & name, ggml_tensor * x, int from_head, int to_head) const;
    ggml_tensor * rows(ggml_tensor * x, int64_t from, int64_t n) const;
    ggml_tensor * by_kind(const std::string & name, ggml_tensor * x, const std::function<ggml_tensor * (const std::string &, ggml_tensor *)> & f) const;
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * normed(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * gated(ggml_tensor * x) const;
    parts_t attention(const std::string & name, parts_t x, const parts_t & c, const parts_t & s);
    parts_t experts(const std::string & name, parts_t x);
    parts_t mlp(const std::string & name, parts_t x);
    parts_t mixed(const std::string & name, parts_t all, const std::function<parts_t (parts_t)> & f);
};

// its sound decoder: that of ACE-Step behind two layers in which all frames see each other. Also "inp_pos" of the frames
struct mtmd_graph_magi_sound : mtmd_graph_ace_sound {
    static constexpr int rate = 44100;
    using mtmd_graph_ace_sound::mtmd_graph_ace_sound;

protected:
    ggml_tensor * before(ggml_tensor * x) override;
};

// the video model of LTX 2.3
struct mtmd_graph_ltx : mtmd_graph_rows {
    static constexpr int n_text = 1024; // rows of the prompt the network reads
    static constexpr int d_head = 128;

    using mtmd_graph_rows::mtmd_graph_rows;

    // rows of the clip's width that n rows of sound fill
    static int64_t sound_rows_wide(int64_t n, int64_t width_sound, int64_t width) { return (n * width_sound + width - 1) / width; }

    std::string net = "dit";
    int n_first = 0; // rows of the first latent frame
    int n_sound = 0; // rows of sound in each pass. The first lane computes them, the others read what the clip needs of them

    // once for each prompt: "inp_text" [the states of all layers of the text model behind each other, n_tokens], "inp_freq" and "inp_pos" to "out" [width, n_text]
    ggml_cgraph * build_text(int n_tokens, int n_states, bool of_sound = false); // of_sound: the rows that the sound reads
    // as mtmd_graph_wan. "inp_freq" [3, width / 2]: a frequency for each two values, in the column of its direction; "inp_pos" [3, tokens]: time, row and column of a token.
    // With sound also "inp_sound" [values, n_passes * n_sound], "inp_sound_text", "inp_sound_pos" (of one pass) and "inp_time_freq"; the velocity of the sound of all passes comes first in "out"
    ggml_cgraph * build_velocity(int n_image, int n_given, int n_passes = 1);

private:
    struct turn_t { ggml_tensor * cos, * sin; }; // [half a head, heads, rows]
    turn_t        turns(ggml_tensor * freq, ggml_tensor * pos, int64_t d) const; // d: head size
    ggml_tensor * turned(ggml_tensor * x, const turn_t & t, int64_t from) const;
    ggml_tensor * linear(const std::string & name, ggml_tensor * x) const;
    int64_t       head_size(const std::string & name) const; // of an attention
    ggml_tensor * heads(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * normed(const std::string & name, const char * proj, const char * norm, ggml_tensor * x) const;
    ggml_tensor * gate(const std::string & name, ggml_tensor * x) const;
    ggml_tensor * gated(const std::string & name, ggml_tensor * out, ggml_tensor * gate) const;
    ggml_tensor * attention(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v) const;
    ggml_tensor * mlp(const std::string & name, ggml_tensor * x) const;
};

// the stages of a picture or video model behind the text encoder, in their order
struct mtmd_gen_image_part {
    const char * name;
    int n_calls;                       // 1, or 2 for many
    std::vector<std::string> prefixes; // of the names of its weights; those of the first one belong to it alone
};
const std::vector<mtmd_gen_image_part> & mtmd_gen_image_parts();

// runs the graphs on the shared backends, not thread-safe
struct mtmd_gen_image_runner {
    const mtmd_model & model;
    mtmd_backends & backends;
    int n_threads;

    // read from the weights
    int n_channels;  // values of a latent cell
    int n_colors;    // of the VAE: 3 or 4
    int n_vae_patch; // side of the pixel square that is one input cell of the VAE
    int n_downscale; // pixels per latent cell in each direction
    int n_patch;     // side of the square of latent cells that is one token
    int n_time;      // frames per latent frame, the first one is alone
    int n_seen;      // values of a latent cell that a video network reads beside the noisy ones: a mask, then the latent of the start picture
    bool two_networks; // one for the high noise levels, one for the others

    mtmd_gen_image_runner(const mtmd_model & model, mtmd_backends & backends, int n_threads);

    bool is_ltx()   const { return model.proj_type == PROJECTOR_TYPE_LTX; }
    bool is_h3()    const { return model.proj_type == PROJECTOR_TYPE_MINIMAX_H3; }
    bool is_h3_image() const { return is_h3() && model.cbx_tensors.count("v.gen.dit.adaln_t_table") > 0; } // a clip of one frame without sound
    bool is_ace()   const { return model.proj_type == PROJECTOR_TYPE_ACE_STEP; }
    bool is_stable_audio() const { return model.proj_type == PROJECTOR_TYPE_STABLE_AUDIO; }
    bool cuts_only() const; // the background remover by itself, no 3D model
    static bool cutter_alone(const std::map<std::string, ggml_tensor *> & tensors);
    bool is_object() const { return model.proj_type == PROJECTOR_TYPE_TRELLIS; } // no pictures: only make_object() runs
    bool is_magi()  const { return model.proj_type == PROJECTOR_TYPE_MAGI; }
    bool is_music() const { return is_ace() || is_stable_audio(); } // a clip of frames of one cell, each a row of its network
    bool is_video() const { return model.proj_type == PROJECTOR_TYPE_WAN || is_ltx() || is_h3() || is_magi() || is_music(); }
    int  latent_frames(int n_frames) const { return is_stable_audio() ? mtmd_graph_stable_audio::latent_frames(mtmd_graph_stable_audio::seconds_of(n_frames)) : is_h3_image() ? 1 : is_h3() ? mtmd_gen_image_h3_latent_frames(n_frames) : 1 + (n_frames - 1) / n_time; }
    bool frames_ok(int n_frames) const { return is_ace() ? n_frames <= mtmd_graph_ace::n_rows_most : is_stable_audio() ? mtmd_graph_stable_audio::seconds_of(n_frames) <= mtmd_graph_stable_audio::n_seconds_most : is_h3_image() ? n_frames == 1 : is_h3() ? n_frames % 17 == 5 : n_frames % n_time == 1; }
    int  text_most() const { return is_ltx() ? mtmd_graph_ltx::n_text : mtmd_graph_wan::n_text; } // rows of a prompt that a video model reads
    int  text_width() const { return is_ace() ? (int) model.cbx_tensors.at("v.gen.dit.condition_embedder.weight")->ne[0] : is_ltx() || is_h3() ? model.hparams.n_embd : model.hparams.projection_dim; } // of the rows that the network reads
    bool is_flux()  const { return model.proj_type == PROJECTOR_TYPE_FLUX2; }
    int layers_of(size_t & bytes) const; // the longest row of numbered parts, and all weights
    void rest(); // nothing of it stays on the card until it is asked again
    bool takes_refs() const { return is_flux() || is_ideogram(); } // reads given pictures beside the prompt and the one it makes
    bool is_flux3() const { return is_flux() && model.cbx_tensors.count("v.gen.dit.emb_in.image.weight") > 0; }
    bool is_krea()  const { return model.proj_type == PROJECTOR_TYPE_KREA2; }
    bool is_ideogram() const { return model.proj_type == PROJECTOR_TYPE_IDEOGRAM4; }
    bool is_z_image() const { return model.proj_type == PROJECTOR_TYPE_Z_IMAGE; }
    bool is_ming() const { return is_z_image() && model.cbx_tensors.count("v.gen.text.query_tokens") > 0; } // the network of Z-Image behind another text encoder
    bool has_text_encoder() const { return is_sd() || is_ming() || is_stable_audio(); }
    bool is_moss_image() const { return model.proj_type == PROJECTOR_TYPE_MOSS_IMAGE; }
    bool is_kandinsky_sr() const { return model.proj_type == PROJECTOR_TYPE_KANDINSKY_SR; }
    bool is_seedvr2() const { return model.proj_type == PROJECTOR_TYPE_SEEDVR2; }
    bool is_hat() const { return model.proj_type == PROJECTOR_TYPE_HAT; }
    bool is_upscaler() const { return model.proj_type == PROJECTOR_TYPE_RELAY_VSR || is_kandinsky_sr() || is_seedvr2() || is_hat() || is_supir(); }
    bool is_supir() const { return is_sd() && model.cbx_tensors.count("v.gen.dit.control.hint.0.weight") > 0; } // the network of Stable Diffusion XL, which sees the picture to make larger
    int  upscale() const { return is_kandinsky_sr() || is_seedvr2() || is_supir() ? upscale_to : is_hat() ? (model.cbx_tensors.count("v.gen.dit.upsample.2.weight") ? 4 : 2) : is_upscaler() ? (int) std::lround(std::sqrt(model.cbx_tensors.at("v.gen.dit.lq_proj_in.conv1.weight")->ne[2] / 3.0) / 4.0) : 1; } // how many times larger its pictures are
    // rgba: n_frames pictures of width * height * 4 bytes, out: the same frames, each side upscale() times as long
    bool upscale(const uint8_t * rgba, int width, int height, int n_frames, uint64_t seed, uint8_t * out);
    // how the next pictures are made larger. factor 0: as the model does by itself, change: how much is drawn anew, 0 to 1, below 0: as published. false: it does not do that factor
    bool upscale_how(int factor, float change);
    int  upscale_to = 2;
    // a 3D object. patches: the picture as mtmd_graph_trellis::build_eye reads it, with 512 and with 1024 pixels a side. said: before each part of the work, false stops
    // looks: of each vertex red, green, blue, metal, rough, alpha, 0 to 1
    bool has_cutter() const; // a background remover is among the files
    bool object_mask(const std::vector<float> & image, std::vector<float> & mask); // mtmd_graph_birefnet
    bool make_object(const std::vector<float> patches[2], uint64_t seed, const std::function<bool(const char *)> & said, struct voxel_mesh & mesh, std::vector<float> & looks);
    bool is_idol() const;
    bool is_flito() const;
    bool gives_bones() const; // SkinTokens or UniRig: a mesh gets bones
    bool is_unirig() const;
    bool gives_motion() const; // GEM-X: a clip of a person becomes a body that moves
    // next: the next frame, 3 bytes a pixel, false = there is none. path: the .glb
    bool make_motion(int width, int height, float fps, const std::function<bool(unsigned char *)> & next, const std::function<bool(const char *)> & said, const std::string & path);
    bool moves_meshes() const; // AnimateAnyMesh: a mesh moves as a sentence says
    bool make_moves(const std::string & prompt, const std::vector<std::array<float, 3>> & given, const std::vector<uint8_t> & strangers, int n_steps, float guidance, uint64_t seed, const std::function<bool(int, int)> & step,
                    std::vector<std::vector<std::array<float, 3>>> & frames);
    bool moves_as_told() const; // HY-Motion: a sentence becomes a figure that moves
    // rows: of the text model. step: of how many, false ends it. path: the .glb
    bool make_told(const std::string & prompt, const float * rows, int n_rows, int n_frames, int n_steps, float guidance, uint64_t seed, const std::function<bool(int, int)> & step, const std::string & path);
    bool is_scene() const; // Grog3D: makes a mesh of all that a picture shows
    bool is_world() const; // makes a scene of a panorama, not a thing of a picture
    bool is_vecshape() const;  // or Hunyuan3D, whose layers are the same
    bool is_hunyuan3d() const;
    bool is_hunyuan3d_coloured() const; // the network that paints is there too
    bool is_direct3d() const; // it begins with VecShape's mesh
    bool is_direct3d_coloured() const; // its third network is there too
    bool is_kandinsky3d() const;
    bool is_kandinsky3d_coloured() const; // the network that paints is there too
    // mesh: up is z and its front at -y. rgba: the picture without its background. looks: 6 values a corner as write_glb() takes them
    bool make_painted(const unsigned char * rgba, int width, int height, uint64_t seed, const std::function<bool(const char *)> & said, const struct voxel_mesh & mesh, std::vector<float> & looks);
    bool make_painted(const struct object_square & picture, uint64_t seed, const std::function<bool(const char *)> & said, const struct voxel_mesh & mesh, std::vector<float> & looks); // that of Hunyuan3D
    // VecShape. patches: as mtmd_graph_vecshape::build_seen reads them
    bool make_shape(const std::vector<float> & patches, uint64_t seed, const std::function<bool(const char *)> & said, voxel_mesh & mesh);
    // looks: red, green and blue of each vertex. patches: at 1024 pixels a side
    bool make_coloured(const std::vector<float> & patches, uint64_t seed, const std::function<bool(const char *)> & said, const voxel_mesh & mesh, std::vector<float> & looks);
    // Direct3D, behind make_shape. patches: at 512 and at 1024 pixels a side
    bool make_finer(const std::vector<float> (& patches)[2], uint64_t seed, const std::function<bool(const char *)> & said, voxel_mesh & mesh);
    // FLiTo. patches: as mtmd_graph_flito::build_seen reads them
    // rgb: [h][w][3], 0 to 1, a panorama
    // patches: of 768 and of 1024 pixels a side. thing: for each patch of the second one, if it shows some of the thing. The mesh lies between -1 and 1, its third axis points up
    bool make_lattice(const std::vector<float> (& patches)[2], const std::vector<uint8_t> & thing, uint64_t seed, const std::function<bool(const char *)> & said, voxel_mesh & mesh);
    bool make_scene(const std::vector<float> & rgb, int w, int h, uint64_t seed, const std::function<bool(const char *)> & said, struct voxel_mesh & mesh, std::vector<float> & looks);
    // skin: of each bone, how much it moves each corner
    bool make_bones(struct voxel_mesh mesh, uint64_t seed, const std::function<bool(const char *)> & said, std::vector<std::array<float, 3>> & joints, std::vector<int> & parents, std::vector<std::vector<float>> & skin);
    // the text model writes bones behind the rows of a mesh. start: how it searches; build: rows in front, words, rows that are answered, rows that are kept
    bool write_bones(int part, const std::vector<float> & front, int n_front, const struct bone_search & start, const std::function<ggml_cgraph * (int, int, int, int)> & build, struct mesh_bones & made);
    bool make_rig(const struct voxel_mesh & mesh, uint64_t seed, const std::function<bool(const char *)> & said, struct mesh_bones & made, std::vector<std::vector<float>> & skin);
    bool make_world(std::vector<float> rgb, int w, int h, const std::function<bool(const char *)> & said, struct splats_fork & splats);
    bool make_splats_lit(const std::vector<float> & patches, uint64_t seed, const std::function<bool(const char *)> & said, struct splats_fork & splats);
    // the same with a model that makes Gaussians. patches: with 1024 pixels a side; pixels: [3][1024][1024], -1 to 1
    bool make_splats(const std::vector<float> & patches, const std::vector<float> & pixels, uint64_t seed, const std::function<bool(const char *)> & said, struct splats_fork & splats);
    float upscale_change = 0.5f;
    bool upscale_tiles(const uint8_t * rgba, int width, int height, int n_frames, uint8_t * out);
    bool upscale_restored(const uint8_t * rgba, int width, int height, int n_frames, uint64_t seed, uint8_t * out); // SeedVR2
    bool upscale_drawn(const uint8_t * rgba, int width, int height, int n_frames, uint64_t seed, uint8_t * out); // SUPIR
    std::vector<float> seen;    // SUPIR: the latent of the picture, which each step reads
    bool sees_noise = false;    // SUPIR: the encoder for a poor picture
    bool upscale_plainly(const uint8_t * rgba, int width, int height, int n_frames, uint8_t * out); // HAT
    bool is_sd()    const { return model.proj_type == PROJECTOR_TYPE_STABLE_DIFFUSION; }
    bool text_changes() const { return is_flux() || is_krea() || is_ideogram() || is_z_image() || is_moss_image() || is_sd(); } // its rows see the noise level, nothing of them is alike in two steps
    // of a pass: slots and sizes as for mtmd_gen_image_layout_build
    mtmd_gen_image_layout layout_of(const std::vector<int32_t> & slots, const std::vector<std::pair<int, int>> & sizes) const;
    int start_text() const { return is_stable_audio() ? mtmd_graph_stable_audio::n_text : is_ming() ? mtmd_graph_ming_text::n_asked + 64 : is_flux3() ? mtmd_graph_flux3::n_text_step : is_flux() ? mtmd_graph_flux::n_text_least : is_sd() ? mtmd_graph_clip::n_places + (model.cbx_tensors.count("v.gen.dit.label_emb.0.0.weight") ? 2 : 0) : is_ltx() ? text_most() : 64; } // rows, for a start that knows no prompt: times and places depend little on them
    // both sides of a picture are a multiple of it
    int  size_multiple() const { return is_sd() ? 64 : is_video() || text_changes() ? n_downscale * n_patch : 32; }

    // rgba: n_frames pictures of width * height * 4 bytes, both sides a multiple of n_downscale; latent: [n_channels, cells of all latent frames]
    // n_grey: of the frames, the last ones, which are not in rgba
    bool encode(const uint8_t * rgba, int width, int height, int n_frames, std::vector<float> & latent, int n_grey = 0, bool ends = false); // ends: the last one given is the last frame
    // MiniMax H3: what a step of a clip knows beside its rows. Its x is the sound, one row of a token for each step of a channel, then the clip
    struct h3_clip { int n_text = 0, n_sound_steps = 0, n_latent = 0, rows = 0, cols = 0; float next = 0.0f; int n_frames = 0; }; // LTX reads rows and cols too. next: the noise at the end of the step
    h3_clip h3;
    bool has_sound() const { return is_music() || model.cbx_tensors.count(is_magi() ? "v.gen.sound.mean" : is_ltx() ? "v.gen.sound.conv_in.weight" : "v.gen.sound.dec_in_proj.weight") > 0; }
    // called after each step but the last, see mtmd_gen_live
    std::function<bool(int step, int n_steps, int width, int height, int n, const uint8_t * data)> live;
    static constexpr int n_front = 128;
    std::vector<float> front; // object_front() of the picture, n_front a side: the colours of an object until its own are made
    // cells: the latent that the steps lead to from here, cell by cell, frame behind frame
    bool show_picture(int step, int n_steps, const std::vector<float> & cells, int w, int h, int n_frames);
    void learn_picture(const std::vector<float> & cells, int w, int h, int n_frames, const uint8_t * rgba, int width, int height, int n_made);
    std::vector<std::vector<float>> sounds; // of the last request, for each time: a value of the left and one of the right channel, and so on
    // x: the rows of the sound behind the last step
    bool decode_sound(const std::vector<float> & x, std::vector<float> & out);
    int sound_rows() const { return is_h3() ? 2 * h3.n_sound_steps : is_magi() ? h3.n_sound_steps : is_ltx() && has_sound() ? h3.n_sound_steps : 0; } // of the clip that h3_begin named
    int sound_values() const { return is_magi() ? mtmd_graph_magi::n_sound_values : is_ltx() ? mtmd_gen_image_ltx_sound_values : (int) mtmd_gen_image_h3_sound_values; }
    int sound_row() const { return is_magi() ? mtmd_graph_magi::n_sound_values : n_channels * n_patch * n_patch; } // values of x for each of these rows
    int sound_rate() const { return is_stable_audio() ? mtmd_graph_stable_audio::rate : is_ace() ? mtmd_graph_ace_sound::rate : is_magi() ? mtmd_graph_magi_sound::rate : is_ltx() ? mtmd_graph_ltx_sound::rate : mtmd_graph_h3_sound::rate; }
    int sound_width() const { return (int) model.cbx_tensors.at("v.gen.dit.audio_patchify_proj.weight")->ne[1]; } // LTX: of its rows in the network
    void h3_begin(int n_text, int n_frames, int rows, int cols) { h3 = { n_text, is_magi() ? mtmd_graph_magi::sound_rows(latent_frames(n_frames)) : is_ltx() ? mtmd_gen_image_ltx_sound_rows(n_frames) : is_h3_image() ? 0 : mtmd_gen_image_h3_sound_steps(n_frames), latent_frames(n_frames), rows, cols, 0.0f, n_frames }; }

    // Stable Diffusion has its text encoder in its file, Ming-Image and Stable Audio one that no text model runs. rows: what the network reads for this prompt and size
    bool encode_text(const std::string & prompt, bool negative, int width, int height, std::vector<float> & rows);
    bool encode_text_ming(const std::string & prompt, std::vector<float> & rows);
    bool encode_text_stable_audio(const std::string & prompt, std::vector<float> & rows);
    // LTX: the states of the text model for a prompt to the rows that its network reads
    bool encode_states(const float * states, int n_tokens, int n_states, std::vector<float> & rows);
    bool encode_music_text(const float * states, int n_text, int n_lyrics, std::vector<float> & rows); // ACE-Step
    bool encode_states_of(const float * states, int n_tokens, int n_states, bool of_sound, std::vector<float> & rows);
    bool decode(const std::vector<float> & latent, int width, int height, int n_frames, uint8_t * rgba);

    int  n_steps = 1; // of the picture to make: the planner compares what all of them take. Set before begin_steps
    // before the first step: brings to the card what all steps need. Each picture of `layouts` (with and without the prompt, n_text rows of it) has its
    // own prefix; with less room the prefixes are left out, then the weights, which are copied for each step then
    void begin_steps(const std::vector<const mtmd_gen_image_layout *> & layouts, const std::vector<int> & n_text);
    // high: the network for the high noise levels runs them. n_passes: of a step, 2 with guidance
    void begin_steps_video(int n_tokens, int n_given, bool high, int n_passes);

    // once, before the first request and before a text encoder is loaded: times the network on each card for pictures of this size, which also loads its kernels
    // and opens the memory pool of each card. begin_steps finds the times then
    void time_cards(const std::vector<const mtmd_gen_image_layout *> & layouts, const std::vector<int> & n_text);
    void time_cards_video(int n_tokens, int n_given, int n_passes);

    // nothing more is to come: gives the memory of all stages back, to be called after an error too. After settle() the weights keep their places
    void end();
    double bytes_to_place() const; // of the weights of all stages that belong on a card
    void drop() { stays = false; end(); } // the weights leave the cards too
    ~mtmd_gen_image_runner() { drop(); }

    // once, before the first request, `warm` runs one step and the decoder: the weights of all stages take their places on the cards beside what is there (the text
    // encoder) and keep them, no request moves one. false: they have no room together, each request brings them stage by stage
    bool settle(const std::function<bool()> & warm);
    bool turns = false; // after it: no room for all weights at once, but every stage ran in its usual way

    // latent: the input pictures, then the noisy picture; time in [0, 1]; texts: rows for each layout of begin_steps(); out: a velocity for each
    bool velocity(const std::vector<float> & latent, const std::vector<const float *> & texts, float time, std::vector<std::vector<float>> & out);
    // latent: the tokens of the clip, the first n_given are free of noise. texts: the rows of each pass and how many; out: a velocity for each
    bool velocity_video(const std::vector<float> & latent, int n_given, const std::vector<int32_t> pos[3], const std::vector<std::pair<const float *, int>> & texts, float time,
        std::vector<std::vector<float>> & out);

private:
    enum { ENCODER, NETWORK_HIGH, NETWORK, DECODER, TEXT, SOUND, OBJECT_EYE, OBJECT_FLOW_PLACES, OBJECT_FLOW_SHAPE_LOW, OBJECT_FLOW_SHAPE, OBJECT_FLOW_LOOKS, OBJECT_PLACES, OBJECT_SHAPE, OBJECT_LOOKS, OBJECT_CUTTER, IDOL_FLOW, IDOL_POINTS, IDOL_SPLATS, FLITO_EYE, FLITO_FLOW, FLITO_COARSE, FLITO_SPLATS, VEC_EYE, VEC_FLOW, VEC_DECODER, FINE_512, FINE_1024, FINE_LOOKS, WORLD_DISTANCE, SCENE_DISTANCES, BONES, KAN_FLOW_LOW, KAN_FLOW, KAN_MESH_LOW, KAN_MESH, KAN_PAINT, HY_EYE, HY_SEEN, HY_PAINT, BODY_FINDER, BODY_POINTS, BODY_MOTION, MOTION_TOLD, RIG_BONES, RIG_SKIN, AAM_POINTS, AAM_NETWORK }; // index in mtmd_gen_image_parts()

    // what a stage wants on the card over its graphs
    struct choice {
        bool weights;
        bool kept;
        int  n_chunks = 1;
        bool cpu = false; // no way on the card
        bool together = false; // one graph for all passes of a step
        bool kept_ram = false; // what is kept lies in RAM
        int  units = 0; // of MAGI 2: places for a layer, instead of what is kept
        bool shared = false; // each of them is one of the parts of a layer
    };
    static std::vector<choice> network_choices(bool with_kept, bool with_together);
    // the stage that runs
    struct running {
        int part = 0;
        std::vector<choice> choices; // the best one first
        std::function<void(ggml_context *)> make_kept;
        std::vector<std::function<ggml_cgraph * ()>> graphs; // the largest ones, to measure them
        std::vector<std::function<ggml_cgraph * ()>> together; // one graph instead of them
        std::vector<std::function<ggml_cgraph * ()>> with_units;
        const std::vector<std::function<ggml_cgraph * ()>> & graphs_of(const choice & c) const { return c.units > 0 ? with_units : c.together ? together : graphs; }
        std::function<ggml_cgraph * (int n)> copies; // the first pass n times in one graph: one for each GPU, to time them at once
        bool one_pass = false; // its graph cannot hold a pass more than once: each GPU is timed alone
        std::vector<std::pair<int, int>> tokens; // of each graph of the network: all, and those of them that a step need not compute again when they are kept
        int least = 1;     // pieces of the network's rows: the pool refused fewer
        int cells = 0;     // latent cells of the longer side of the picture, for the decoder
        std::string shape; // of the picture, for the plan
        size_t i_choice = 0;
        bool   one_card = false; // the split was given up
        std::function<ggml_cgraph * ()> pair; // both passes of a step at once, each with pair_rows rows and on a GPU of its own
        int    pair_rows = 0;
        bool pair_keeps = false; // each keeps a history (make_kept)
        bool pair_apart = false; // each card computes a pass of its own, else half of the rows of one
        bool   alone    = false; // the weights of the other stages have to leave
    } stage;

    mtmd_stage_card    card;
    mtmd_stage_manager stages; // behind the card: it gives back first

    // where the graphs of the stage find the weights: on the card, else in RAM
    mtmd_gen_image_weights weights;
    ggml_context_ptr        ctx_ram; // weights that the drive holds, for a stage that has no room for them on the card
    ggml_backend_buffer_ptr buf_ram;
    ggml_backend_buffer_ptr buf_kept; // the kept state of a stage that has no room for it on the card

    int n_chunks = 1; // of the graphs of the network
    int n_layers = 0; // of them, 0: all

    // The stage on several GPUs. This code only says what each way asks of a GPU and carries out a division; the planner (src/llama-jobplan-fork.h) times the GPUs, divides and picks
    std::unique_ptr<mtmd_cards>       cards; // the GPUs, while a stage may run on them
    std::unique_ptr<mtmd_split_cards> split; // the network runs on parts of its matrices, one on each GPU
    std::vector<int>                  split_to;     // its division
    size_t                            split_choice = 0;
    int                               split_pieces = 1;
    std::unique_ptr<mtmd_lane_cards>  lanes; // each GPU computes a part of the rows of the tokens, or of every frame
    template <typename T> void set_lanes(T & g) const;
    bool enter_plan(int n_before = 0); // false: the first GPU runs the stage alone
    std::vector<gpu_now> gpus_now() const;
    gpu_job network_job(const std::vector<gpu_now> & now);
    bool    by_cells() const { return stage.part == ENCODER || stage.part == DECODER; } // several GPUs share the cells of the frames, not the rows of a pass
    gpu_job cells_job(const std::vector<gpu_now> & now);
    // what a stage asks of the GPUs
    std::vector<double> time_network(const std::vector<size_t> & gpus); // seconds of a step on each with all weights there, from a network of one and of two layers; 0: it cannot run them
    gpu_share network_on_one(double seconds, double bytes, const gpu_now & gpu);
    std::vector<gpu_share> network_on_rows(const std::vector<double> & seconds, const std::vector<int> & to);
    std::vector<gpu_share> network_on_matrices(const std::vector<double> & seconds, const std::vector<int> & to);
    std::vector<gpu_share> stage_on_cells(const std::vector<double> & seconds, const std::vector<int> & to, double beyond);
    double                 cells_beyond(); // cells that a GPU computes at a border to another one, beside its own
    // Sets n_chunks: the fewest pieces of `rows` rows that have room on every GPU beside the places of the weights that go ahead, else without those (ppx_passes, as the passes of a
    // text's prompt). least: fewer were refused. measure(places): bytes of the graph on each GPU. false: none has room
    bool fit_pieces(int rows, int least, const std::vector<double> & room, const std::function<std::vector<double>(bool places)> & measure);
    int  rows_of(const choice & c) const; // of the largest graph of this choice
    double n_ops = 0.0; // operations of a layer in one piece
    void count_ops(ggml_cgraph * gf);
    // a division takes its places
    void open_lanes();
    bool fit_rows(const std::vector<int> & to);
    bool fit_cells(const std::vector<int> & to);
    bool fit_matrices(const std::vector<int> & to);
    bool take_lanes(const std::vector<int> & to);
    const std::function<ggml_cgraph * ()> & whole_step() const { return stage.together.empty() ? stage.graphs[0] : stage.together[0]; }

    bool stays   = false; // the weights keep their places between two requests
    bool settled = false; // they have them, and where the network runs is decided
    bool smaller = false; // a stage found no room for its usual way
    std::unique_ptr<mtmd_lane_cards> home; // `lanes` with the weights of all stages, while no graph runs on them
    bool from_home = false;                // `lanes` goes back there
    void drop_home(); // the weights are in RAM again
    static std::vector<std::string> all_prefixes();
    // a step sends less when each matrix serves all its passes, although their graph takes more room (--moe media-passes=0: never)
    bool together_sends_less();
    std::pair<int, int> rows_of_a_step() const; // of the pictures to make, of all tokens
    void time_cards(running next);
    // auto layer offload (--moe media-layers=auto|all|N): which weights of the networks wait in RAM, from the seconds of a step on the first GPU
    // seconds: that a GPU computes for one graph. n: so many layers stay, -1: the rule decides
    void pick_layers(double seconds, int n = -1);
    double graph_seconds = 0.0; // of pick_layers
    double link_load = 0.0;     // time to send all layers against the time to compute them
    int    n_stay = 0, n_of = 0; // layers of a network that stay, and all
    bool   searching = false;   // the start compares numbers of layers
    double fewest_layers(const std::function<double()> & run); // the measured check of the rule, seconds of a step
    running steps_of(const std::vector<const mtmd_gen_image_layout *> & layouts, const std::vector<int> & n_text);
    running steps_of_video(int n_tokens, int n_given, bool high, int n_passes);
    double bytes_in_ram(int part) const; // of the weights that are its own, 0: only the drive holds some of them
    // the planner's word for a step in seconds, 0: none, and what the steps took
    double claim = 0.0;
    double alone = 0.0;       // the same step on the first GPU, as it was timed
    bool   one_wins = false;  // several GPUs were measured slower than that: not asked again
    bool   missed   = false;  // the last way was
    std::string claim_job, claim_way; // whose it is
    double claim_size = 1.0;
    bool   all_steps = false; // nothing is reused, the start measures
    std::vector<double> took;
    double last_step = INFINITY; // seconds
    void compare_claim();
    std::vector<ggml_fp16_t> near_rows; // ACE-Step: the mask of its network, for one length
    std::pair<std::string, size_t> said; // the stage and the bytes of its weights on the card that were warned about

    // tensors that several graphs read and write, on each card in front of its graphs or in RAM
    struct kept_tensors {
        std::vector<ggml_context_ptr> ctx; // of each card
        std::vector<std::unique_ptr<mtmd_no_place>>  no_places; // until they take one
        std::vector<std::unique_ptr<mtmd_pool_hold>> holds;
        std::vector<ggml_backend_buffer_ptr> bufs;
        ggml_context * add(size_t n_tensors);
        bool take(const std::vector<ggml_backend_t> & cards, bool in_ram); // false: no room
        ~kept_tensors() { while (!holds.empty()) { holds.pop_back(); } } // the last one first
    };
    std::vector<ggml_backend_t> cards_now() const; // that compute a part of the stage

    // kept by the stage
    std::vector<const mtmd_gen_image_layout *> layouts;
    std::vector<int> n_text; // rows of each
    std::vector<mtmd_gen_image_prefix> prefixes;
    mtmd_gen_image_history history;
    upscale_windows windows; // of the request that runs
    std::unique_ptr<kept_tensors> kept_parts; // the history of the decoder on several cards
    std::unique_ptr<mtmd_gen_image_graph> graph; // the one that runs
    const mtmd_gen_image_graph::middle * mid = nullptr; // of the graph that is built
    ggml_backend_sched_ptr sched_cpu; // for a stage that has no way on the card
    // `graph` keeps its place in the pool of one card for the next steps of the same name, as in mtmd_split_cards and mtmd_lane_cards. Not beside a chat model, which uses the pool in between
    std::unique_ptr<mtmd_pool_lease> placed;
    std::string   placed_as;
    ggml_cgraph * placed_gf = nullptr;
    const void *  text_lies = nullptr; // the text in placed_gf, of the request that runs. Not only that one lies there: the passes of a clip run in the same graph (both had the first one's text earlier)
    const void *  text_now  = nullptr; // of the pass that is computed
    void unplace() { placed.reset(); placed_as.clear(); text_lies = nullptr; }
    ggml_cgraph * inputs_on_card(ggml_cgraph * gf);

    // brings the stage to the card with the first choice that has room; false: none has
    bool enter(running next);
    bool enter_choice();
    bool enter_pair(); // two GPUs with room for a pass each
    // the pool had no room for a graph after all: without the other stages, then with the next choice
    bool enter_smaller();
    void leave();
    // weights of the stage that only the drive holds
    void read_to_ram(const std::string & prefix);

    // these passes in one graph
    ggml_cgraph * build_network(const std::vector<size_t> & which);
    bool run_passes(size_t from, size_t to, const std::vector<float> & latent, const std::vector<const float *> & texts, float time, std::vector<std::vector<float>> & out, bool & no_room);
    using inputs = std::vector<std::pair<std::string, std::pair<const void *, size_t>>>;
    // MAGI 2: more weights than RAM. Some layers (model.rolling) take turns in one place in RAM: the network runs in parts, and while the layers between them compute the next one is read
    std::vector<std::pair<int, int>> magi_parts(const std::vector<int> & alone) const; // layers [from, to) of each graph; these have one of their own
    ggml_cgraph * build_magi(int n_clip, int from, int to);
    bool velocity_magi(const std::vector<float> & x, const std::vector<std::pair<const float *, int>> & texts, float time, std::vector<std::vector<float>> & out);
    // The large layers of MAGI 2, all alike, are sent whole and ahead. Places on the cards hold one each: two are landing places, on two cards when there are two, and while the layer in one
    // computes the next one lands in the other. The layers in the places left over stay there. A few matrices ahead hid little: an expert takes longer to come than to compute, attention does not
    // Two GPUs can also share each layer (mtmd_graph_magi::here): then a place has a part on each card, and both parts land at the same time
    struct magi_unit { std::vector<std::pair<size_t, std::vector<ggml_tensor *>>> on; int layer = -1; std::shared_future<void> ready; }; // ready: set when the layer is on its way
    struct magi_card {
        std::unique_ptr<mtmd_backends> own; // nullptr: the first card, its places are the stage's kept part
        mtmd_backends *         backends = nullptr;
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
    };
    struct magi_units {
        std::vector<magi_card> cards;
        std::vector<magi_unit> all;
        std::vector<size_t>    land;  // those of `all` where layers land
        std::vector<int>       order; // the layers that land
        std::unique_ptr<mtmd_cards>      shared_cards;
        std::unique_ptr<mtmd_lane_cards> shared; // set: the cards share each layer
        std::vector<ggml_tensor *> rows_here;    // of each of these cards, its rows
        ggml_backend_buffer_ptr rows; // between two layers, a card reads and writes it over the whole link
        std::shared_future<void> load; // the last one on its way, they come one after the other
        ~magi_units() { if (load.valid()) { load.wait(); } } // before the places go
    };
    std::unique_ptr<magi_units> units;
    double layer_seconds = 0.0;             // of computing a large layer the way that plan_units() took, 0: not timed
    std::atomic<double> read_seconds { 0.0 }; // of the last layer read from the drive
    std::vector<std::vector<ggml_tensor *>> units_here; // of the first card
    std::vector<int> magi_large() const;
    ggml_tensor * rows_first = nullptr; // rows_here of the first card
    std::vector<std::string> magi_names(int layer, size_t part = 0, size_t n_parts = 1) const; // of the weights that this card of n needs
    size_t magi_bytes(ggml_backend_dev_t dev, size_t part = 0, size_t n_parts = 1) const; // of such a place
    std::vector<ggml_tensor *> magi_place(ggml_context * ctx, size_t part = 0, size_t n_parts = 1) const;
    ggml_cgraph * build_shared(const mtmd_lane_cards & cards, const magi_unit & u, const std::vector<ggml_tensor *> & here, int n_clip, int layer);
    bool open_shared(int n_clip);
    void plan_units(); // the planner puts the faster way of the two first in stage.choices
    std::vector<double> time_units(const std::vector<size_t> & gpus, int n_clip); // seconds of all large layers on each of them, from one layer that it computes. 0: no room for one
    void fill_units(const std::vector<int> & large);
    bool compute_shared(magi_unit & u, int n_clip, int layer, const inputs & inp);
    ggml_cgraph * build_unit(const magi_unit & u, ggml_backend_sched_t sched, ggml_backend_t on, int n_clip, int layer);
    void open_units(int n_clip);
    void send_layer(magi_unit & u, int layer); // the caller waits for `load`
    magi_unit & unit_with(int layer);
    void verify_layer(const magi_unit & u, int layer) const; // --moe verify=1: the bytes in the place against those in RAM
    bool compute_unit(magi_unit & u, int n_clip, int layer, const inputs & inp);
    void roll_begin(int layer);
    void roll_wait(int layer);
    int               rolled = -1; // the layer that lies in that place, or is on its way there
    std::future<void> rolling;
    std::vector<float> magi_rows;  // between two parts
    ggml_cgraph * build_network_video(int n_tokens, int n_given, int n_passes);
    // a step of n_passes passes, run(from, to) computes these in one graph: all of them, or each its own as the way wants it. The way changes when the pool has no room after all
    // The start needs no whole step: short networks load the kernels and tell how long one takes
    bool step(size_t n_passes, const std::function<bool(size_t from, size_t to, bool & no_room)> & run);
    std::unique_ptr<mtmd_graph_vae> make_vae(const mtmd_gen_image_weights & weights, mtmd_gen_image_history * history) const;
    bool vae_by_cells = false; // several GPUs can share it: only where its graphs know lanes, upscalers have others
    ggml_cgraph * build_vae(bool encode, int width, int height, int n_frames, bool first, int n_ahead, int n_clips = 1);
    // a graph of the text stage, on the card or else on the CPU
    bool run_text(const std::string & shape, const std::function<ggml_cgraph * ()> & build, const std::vector<std::pair<std::string, std::pair<const void *, size_t>>> & inp, std::vector<float> & rows);

    // runs a clip through the VAE: in one piece, else in the tiles with the least work that have room, else on the CPU
    bool run_vae(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<float> & inp, std::vector<float> & out);
    bool run_vae(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<const std::vector<float> *> & inps, std::vector<std::vector<float>> & outs); // clips of the same size
    // runs its groups one after the other, `inp` and `out` hold all frames; the history stays on the card. The decoder reads n_group_ahead latent frames of the next group too
    int n_group = 1, n_group_ahead = 0;
    // no_room: the card has none for this size
    bool decode_h3(const std::vector<float> & latent, int width, int height, int n_frames, std::vector<float> & pixels);
    // each: takes the result of a group instead of `out`; the first group may come again
    // several clips: two at once where each of two GPUs has room for one
    bool run_clips(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<const std::vector<float> *> & inps, std::vector<std::vector<float>> & outs, bool cpu, bool & no_room,
        const std::function<void(size_t i_group, const std::vector<float> & part)> & each = nullptr,
        bool only_pair = false); // no room where two GPUs cannot take one each
    bool run_groups(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<float> & inp, std::vector<float> & out, bool cpu, bool & no_room, const std::function<void(size_t i_group, const std::vector<float> & part)> & each = nullptr);

    using voxels = std::vector<std::array<int32_t, 3>>;
    std::map<std::string, latent_look> looks; // learned here
    std::string look_name() const;
    const latent_look * look_of(const std::string & name) const;
    void learn(const std::string & name, const std::vector<float> & cells, int n_values, const std::vector<float> & made, int n_out);
    bool show_object(int step, int n_steps, int part, const voxels & at, const std::vector<float> & x, const std::vector<float> & shape, int side);
    struct object_steps { int n_steps; float shift, guidance, rescale; int side; float guided_from = mtmd_graph_trellis::guided_from, guided_to = 1.0f; std::vector<float> levels = {}; }; // side: places of the grid. levels: of the noise with the last 0, empty: made of the shift
    struct object_net { // a network that takes noise to the latent of a thing
        int part, n_rows;
        std::string shape;
        std::function<std::function<ggml_cgraph * ()>(bool with, bool without)> builds; // a pass with the picture, one without, or both, each on its GPU
        std::function<inputs(const std::string & of, bool with, const std::vector<float> & x, const std::vector<float> & time)> give; // of: the end of the names
        std::function<std::vector<float>(float level)> waves;                          // of the time, or empty: those of TRELLIS
        std::function<std::vector<float>(const std::vector<float> & x)> reads;          // what it reads of x, or empty: x itself
        std::function<bool(int step, int n_steps, const std::vector<float> & end)> show; // end: where it would arrive from here
        std::function<void(int step, float next, std::vector<float> & made, std::vector<float> & x)> renews; // where the network makes the thing itself and not the way to it: x at the level `next`
        std::function<void(std::vector<float> & made, const std::vector<float> & without)> mixes; // the guidance, where not all values of a row have the same
    };
    bool object_walk(const object_net & net, const object_steps & how, std::vector<float> & x);
    bool object_see(const std::vector<float> & patches, int w, int h, std::vector<float> & seen, const std::vector<int> & after = {});
    // taken: which voxels are there, empty: all. The others stay 0
    bool object_fine(int part, const voxels & blocks, int n_grid, const std::vector<float> & seen, const object_steps & how, uint64_t seed, std::vector<float> & x, const std::vector<uint8_t> & taken = {});
    bool object_flow(int part, const voxels & at, const std::vector<float> & seen, const std::vector<float> & beside, const object_steps & how, std::vector<float> & x, const std::vector<float> & points = {});
    bool object_places(const std::vector<float> & latent, voxels & at, bool fine = false); // fine: 64 places a side, else 32
    bool lattice_mesh(int part, const std::vector<std::array<float, 3>> & places, const std::vector<float> & x, int n_side, float level, voxel_mesh & mesh);
    // run: over some voxels and their rows; reach: how many voxels around one it reads
    bool object_sliced(const voxels & at, const std::vector<float> & x, int reach, const std::function<bool(const voxels & at, const std::vector<float> & x, std::vector<float> & made, bool may_cpu)> & run,
                       std::vector<float> & made, int & n_slices, size_t & n_most);
    bool object_decode(int part, voxels & at, std::vector<float> x, std::vector<std::vector<float>> & splits, std::vector<float> * out);
    // a network over n tiles that know nothing of each other, on two GPUs two at once. network: of 1 or 2 tiles. give: the inputs of tile i, whose values stay until the next call for this
    // slot, 0 or 1. take: what it made of tile i, again when it began anew in a smaller way
    using tile_network = std::function<std::function<ggml_cgraph * ()>(int n_tiles)>;
    bool run_tiles(const std::string & shape, const tile_network & network, size_t n, const std::function<inputs(size_t i, int slot)> & give, const std::function<void(size_t i, const std::vector<float> & made)> & take, bool may_cpu, int part = NETWORK);
    struct distances { int w = 0, h = 0; float scale = 1.0f; std::vector<float> points, normals, there; }; // [h][w][3], the third value of a point is a logarithm. there: above 0 where a surface is
    bool see_distances(const std::vector<float> & rgb, int w, int h, int n_exact, distances & res);        // n_exact: rounds of the network that makes them exact
    bool run_part(int part, const std::string & shape, const std::function<ggml_cgraph * ()> & build, const inputs & inp, std::vector<float> & out, bool may_cpu = true); // may_cpu: where no card has room
    // no_room: set when the pool holds something for the stage but has no room for the graph, which did not run then
    // more: other results of the graph, by name and with their size
    bool compute(const std::function<ggml_cgraph * ()> & build, const inputs & inp, std::vector<float> & out, bool & no_room, const std::string & as = "",
                 std::vector<std::pair<std::string, std::vector<float>>> * more = nullptr, void * out_at = nullptr); // out_at: "out" goes there, not into the vector

    // a pass of the network; with --moe stepreuse its middle layers are left out when they would hardly add anything else than in the last step that computed them
    // key: of the pass in each step; n_rows: of its tokens; again: false when the pass also writes what later steps read
    bool compute_network(const std::function<ggml_cgraph * ()> & build, const inputs & inp, const void * key, int n_rows, bool again, std::vector<float> & out, bool & no_room,
                         const std::string & as, int n_passes = 1);
    struct kept_middle {
        mtmd_middle_gauge gauge;
        mtmd_gen_image_graph::middle of;
        kept_tensors tensors;
    };
    std::vector<std::pair<const void *, std::unique_ptr<kept_middle>>> middles; // in the order of their places
    bool no_middles = false; // the cards have no room for them
    kept_middle * middle_of(const void * key, int n_rows, int n_more); // n_more: rows of sound in front of them; nullptr: no room
    void drop_middles() { while (!middles.empty()) { middles.pop_back(); } }
};
