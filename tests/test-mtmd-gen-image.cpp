#include "scene-points-fork.h"
#include "testing.h"

#include "mtmd-gen-image.h"
#include "../common/splat-file-fork.h"
#include "object-picture-fork.h"
#include "voxel-mesh-fork.h"
#include "gen-music-text-fork.h"
#include "mtmd-parts.h"
#include "mtmd-helper.h"
#include "mtmd-lane-card.h"
#include "llama-fork.h"

#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <set>
#include <numeric>
#include <string>
#include <vector>

// the expected noise levels are the formulas of the reference (stable-diffusion.cpp, FluxScheduler with the values of Qwen-Image-2.1),
// computed in double precision with python: see the comment of each case

template <typename T> static void alike(testing & t, const std::string & what, const std::vector<T> & want, const std::vector<T> & got) { // a vector has no printer
    std::string text;
    for (const auto & v : got) {
        text += " " + std::to_string(v);
    }
    t.assert_true(what + ":" + text, want == got);
}

static void test_sigmas(testing & t) {
    auto close_to = [&](const std::string & name, const std::vector<float> & got, const std::vector<double> & want) {
        t.assert_equal(name + ": size", want.size(), got.size());
        for (size_t i = 0; i < want.size() && i < got.size(); i++) {
            t.assert_true(name + " " + std::to_string(i), std::fabs(got[i] - want[i]) < 2e-6);
        }
    };
    // 512 x 512 pixels in 4 steps: shift = exp(1024 * 0.4 / 7936 + 0.5 - 256 * 0.4 / 7936), stretched to end at 0.02
    close_to("512 x 512 pixels in 4 steps", mtmd_gen_image_sigmas(4, 1024), { 1.0000000, 0.7492683, 0.4325880, 0.0200000, 0.0000000 });
    // 1024 x 1024 pixels in 20 steps: shift = exp(4096 * 0.4 / 7936 + 0.5 - 256 * 0.4 / 7936), stretched to end at 0.02
    close_to("1024 x 1024 pixels in 20 steps", mtmd_gen_image_sigmas(20, 4096), { 1.0000000, 0.9722365, 0.9430112, 0.9122054, 0.8796874, 0.8453105, 0.8089103, 0.7703031, 0.7292817, 0.6856123, 0.6390301, 0.5892336, 0.5358782, 0.4785681, 0.4168468, 0.3501847, 0.2779637, 0.1994582, 0.1138107, 0.0200000, 0.0000000 });
    close_to("one step", mtmd_gen_image_sigmas(1, 1024), { 1.0, 0.0 });
    // FLUX.2, 1024 x 1024 pixels in 4 steps: shift = exp(m + (m - n) / 190 * (4 - 200)), m = 4096 * 0.00016927 + 0.45666666, n = 4096 * 8.73809524e-5 + 1.89833333; not stretched
    close_to("FLUX.2, 1024 x 1024 pixels", mtmd_gen_image_sigmas(4, 4096, mtmd_gen_image_shift_flux(4096, 4), 0.0f), { 1.0000000, 0.9673840, 0.9081439, 0.7672000, 0.0 });
    // 1360 x 1360: above 4300 tokens the number of steps has no say, shift = exp(7225 * 0.00016927 + 0.45666666)
    // Krea 2: the published settings, exp(1.15) at 1280 x 1280 pixels and for the distilled model at every size
    t.assert_true("Krea 2, shift at 6400 tokens", std::fabs(mtmd_gen_image_shift_krea(6400) - std::exp(1.15f)) < 1e-5f && std::fabs(mtmd_gen_image_shift_krea(256) - std::exp(0.5f)) < 1e-5f);
    // FLUX.3 klein: 6.93 u / (1 + 5.93 u) with u = 1 - i / steps, at every size
    close_to("FLUX.3 klein, 4 steps", mtmd_gen_image_sigmas(4, 4096, 6.93f, 0.0f), { 1.0000000, 0.9541074, 0.8738966, 0.6978852, 0.0 });
    close_to("FLUX.2, 1360 x 1360 pixels", mtmd_gen_image_sigmas(4, 7225, mtmd_gen_image_shift_flux(7225, 4), 0.0f), { 1.0000000, 0.9414894, 0.8428572, 0.6413044, 0.0 });
}

static void test_layout(testing & t) {
    // 3 text tokens, then a picture of 2 rows and 4 columns: time stays, rows and columns count from the middle
    const auto l = mtmd_gen_image_layout_build({ 0, 0, 0 }, { { 2, 4 } });
    t.assert_equal("prefix", 3, l.n_prefix);
    t.assert_equal("tokens", 11, l.n_tokens());
    t.assert_equal("segments", (size_t) 2, l.segments.size());
    t.assert_true("time",   l.pos[0] == std::vector<int32_t>({ 0, 1, 2,  3,  3,  3, 3,  3,  3,  3, 3 }));
    t.assert_true("row",    l.pos[1] == std::vector<int32_t>({ 0, 1, 2, -1, -1, -1, -1, 0,  0,  0, 0 }));
    t.assert_true("column", l.pos[2] == std::vector<int32_t>({ 0, 1, 2, -2, -1,  0, 1, -2, -1,  0, 1 }));

    // an odd side has its extra token before the middle
    t.assert_true("odd", mtmd_gen_image_layout_build({ 0 }, { { 1, 3 } }).pos[2] == std::vector<int32_t>({ 0, -2, -1, 0 }));

    // an input picture of 2 x 4 latent tokens stands in the place of 2 rows of the text encoder and moves the time by its longer side
    const auto e = mtmd_gen_image_layout_build({ 0, 1, 1, 0 }, { { 2, 4 }, { 2, 2 } });
    t.assert_equal("edit: prefix", 10, e.n_prefix);
    t.assert_equal("edit: tokens", 14, e.n_tokens());
    t.assert_equal("edit: segments", (size_t) 4, e.segments.size());
    t.assert_equal("edit: second text starts at row", 3, e.segments[2].text_start);
    t.assert_equal("edit: time of the second text", 5, e.pos[0][9]);
    t.assert_equal("edit: time of the new picture", 6, e.pos[0][10]);

    auto throws = [&](const std::string & name, const std::vector<int32_t> & slots, const std::vector<std::pair<int, int>> & sizes) {
        bool thrown = false;
        try {
            mtmd_gen_image_layout_build(slots, sizes);
        } catch (const std::runtime_error &) {
            thrown = true;
        }
        t.assert_true(name, thrown);
    };
    throws("picture without a slot", { 0 },       { { 2, 4 }, { 2, 2 } });
    throws("slot without a picture", { 0, 1, 1 }, { { 2, 2 } });
    throws("slot of a wrong size",   { 1 },       { { 2, 4 }, { 2, 2 } });
}

static void test_layout_flux(testing & t) {
    // 3 text tokens, then a picture of 2 rows and 4 columns: the text counts its own places, the picture its rows and columns
    const auto l = mtmd_gen_image_layout_flux(3, 2, 4);
    // two given pictures of 1 x 2 and 2 x 1 between the prompt and the picture: the places of each begin anew, and 10 and 20 tell them apart (flux2, encode_image_refs)
    const auto refs = mtmd_gen_image_layout_refs(3, std::vector<std::pair<int, int>> { { 1, 2 }, { 2, 1 }, { 2, 4 } });
    t.assert_true("given pictures", refs.n_prefix == 3 && refs.n_tokens() == 3 + 2 + 2 + 8 && refs.which == std::vector<int32_t>({ 0, 0, 0, 10, 10, 20, 20, 0, 0, 0, 0, 0, 0, 0, 0 }) &&
        refs.pos[1][4] == 1 && refs.pos[0][6] == 1 && refs.pos[0][7] == 0 && std::equal(l.pos[1].begin() + 3, l.pos[1].end(), refs.pos[1].begin() + 7));
    t.assert_true("none given", mtmd_gen_image_layout_refs(3, std::vector<std::pair<int, int>> { { 2, 4 } }).which.empty());
    t.assert_equal("tokens", 11, l.n_tokens());
    t.assert_true("rows",          l.pos[0] == std::vector<int32_t>({ 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1 }));
    t.assert_true("columns",       l.pos[1] == std::vector<int32_t>({ 0, 0, 0, 0, 1, 2, 3, 0, 1, 2, 3 }));
    t.assert_true("place in text", l.pos[2] == std::vector<int32_t>({ 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0 }));
}

static void test_fit_size(testing & t) {
    using size = std::pair<int, int>;
    t.assert_true("same picture",   mtmd_gen_image_fit_size(1024, 1024, 1024 * 1024) == size(1024, 1024));
    t.assert_true("wide picture",   mtmd_gen_image_fit_size(1920, 1080, 1024 * 1024) == size(1376, 768));  // 1365.3 x 768
    t.assert_true("narrow picture", mtmd_gen_image_fit_size(10, 160, 64 * 64) == size(32, 256));           // 16 x 256
}

static void test_philox(testing & t) {
    // the published first values of torch.randn on a CUDA card with seed 0; Philox4x32-10 computed in python gives the same
    const std::vector<float> want = { -0.924663f, -0.425344f, -2.643846f, 0.145184f, -0.120867f, -0.579726f, -0.622851f, -0.328387f, -1.074542f, -0.363144f, -1.671051f, 2.265505f };
    const auto got = mtmd_gen_image_philox(0, want.size());
    for (size_t i = 0; i < want.size(); i++) {
        t.assert_true("seed 0, value " + std::to_string(i), std::fabs(got[i] - want[i]) < 5e-6f);
    }
    t.assert_true("seed 42", std::fabs(mtmd_gen_image_philox(42, 2)[1] - 2.161374f) < 5e-6f);
}

static void test_pack(testing & t) {
    t.assert_true("channels of a token lie together",
            mtmd_gen_image_pack({ 1, 2, 3, 10, 20, 30 }, 2) == std::vector<float>({ 1, 10, 2, 20, 3, 30 }));
}

static void test_frames(testing & t) {
    t.assert_true("one frame",  mtmd_gen_image_frame_groups(1)  == std::vector<int>({ 1 }));
    t.assert_true("five",       mtmd_gen_image_frame_groups(5)  == std::vector<int>({ 1, 4 }));
    t.assert_true("seventeen",  mtmd_gen_image_frame_groups(17) == std::vector<int>({ 1, 4, 4, 4, 4 }));

    std::vector<int32_t> pos[3];
    mtmd_gen_image_video_positions(2, 1, 3, pos);
    t.assert_true("time",   pos[0] == std::vector<int32_t>({ 0, 0, 0, 1, 1, 1 }));
    t.assert_true("row",    pos[1] == std::vector<int32_t>({ 0, 0, 0, 0, 0, 0 }));
    t.assert_true("column", pos[2] == std::vector<int32_t>({ 0, 1, 2, 0, 1, 2 }));
}

static void test_ltx(testing & t) {
    t.assert_true("one latent frame",      mtmd_gen_image_latent_groups(1, 3, 1)  == std::vector<int>({ 1 }));
    t.assert_true("33 frames in 5",        mtmd_gen_image_latent_groups(5, 3, 1)  == std::vector<int>({ 3, 2 }));
    t.assert_true("121 frames in 16",      mtmd_gen_image_latent_groups(16, 3, 1) == std::vector<int>({ 3, 3, 3, 3, 4 }));
    t.assert_true("one by one, none ahead", mtmd_gen_image_latent_groups(3, 1, 0) == std::vector<int>({ 1, 1, 1 }));

    // the first latent frame is one frame of 1/24 s, each other one is 8 of them; a cell has 32 pixels
    const std::vector<int32_t> pos[3] = { { 0, 1 }, { 0, 2 }, { 0, 31 } };
    const auto at = mtmd_gen_image_ltx_places(pos);
    const std::vector<double> want = { 0.5 * (0 + 1) / 24 / 20 * 2 - 1, 16.0 / 2048 * 2 - 1, 16.0 / 2048 * 2 - 1, 0.5 * (1 + 9) / 24 / 20 * 2 - 1, 80.0 / 2048 * 2 - 1, 1008.0 / 2048 * 2 - 1 };
    for (size_t i = 0; i < want.size(); i++) {
        t.assert_true("place " + std::to_string(i) + ": " + std::to_string(at[i]) + ", not " + std::to_string(want[i]), at.size() == want.size() && std::fabs(at[i] - want[i]) < 1e-6);
    }
    // a given last picture of 121 frames: rows of its own behind the first frame, in the cells of it, over the one frame at 120/24 s
    std::vector<int32_t> two[3];
    mtmd_gen_image_video_positions(16, 1, 2, two);
    mtmd_gen_image_ltx_add_end(two, 121);
    const auto ends = mtmd_gen_image_ltx_places(two);
    t.assert_true("one more frame of rows", two[0].size() == 34 && two[1].size() == 34 && two[2].size() == 34 && two[0][1] == 0 && two[0][4] == 1);
    t.assert_true("the last picture", std::fabs(ends[2 * 3] - (120.5 / 24 / 20 * 2 - 1)) < 1e-6 && ends[2 * 3 + 2] == ends[2] && ends[3 * 3 + 2] == ends[3 + 2] && ends[2 * 3 + 2] != ends[3 * 3 + 2]);
    // 4096 values: 2 pairs stay, then 682 speeds for time, row and column in turn
    const auto f = mtmd_gen_image_ltx_freqs(3, 4096);
    const double half_pi = 1.5707963267948966;
    t.assert_true("the first values are not turned", f.size() == 3 * 2048 && std::all_of(f.begin(), f.begin() + 6, [](float v) { return v == 0.0f; }));
    t.assert_true("the slowest speeds", std::fabs(f[2 * 3 + 0] - half_pi) < 1e-5 && std::fabs(f[3 * 3 + 1] - half_pi) < 1e-5 && std::fabs(f[4 * 3 + 2] - half_pi) < 1e-5 && f[2 * 3 + 1] == 0.0f);
    t.assert_true("the fastest speed", std::fabs(f[2047 * 3 + 2] - 1e4 * half_pi) < 0.1);
}

static void test_tensor_names(testing & t) {
    const std::string at = "v.gen.dit.transformer_blocks.", longest = ".audio_to_video_attn.to_gate_logits.";
    std::set<std::string> all;
    for (int il : { 0, 7, 47 }) {
        for (const char * end : { "weight", "bias" }) {
            const std::string name = mtmd_tensor_name(at + std::to_string(il) + longest + end), first = mtmd_tensor_name(at + "0" + longest + end);
            t.assert_true(name + " fits", name.size() < GGML_MAX_NAME && all.insert(name).second);
            t.assert_equal("the same behind the layer number", first.substr(at.size() + 1), name.substr(at.size() + std::to_string(il).size()));
        }
    }
    t.assert_equal("a name that fits stays", std::string("v.gen.dit.transformer_blocks.3.attn1.to_q.weight"), mtmd_tensor_name("v.gen.dit.transformer_blocks.3.attn1.to_q.weight"));
    const std::string none = mtmd_tensor_name("v.gen." + std::string(90, 'a') + ".weight"), late = mtmd_tensor_name("v.gen." + std::string(60, 'b') + ".4.c.weight");
    t.assert_true("without a layer number, or with one far behind", none.size() == GGML_MAX_NAME - 1 && late.size() == GGML_MAX_NAME - 1 && none.substr(none.size() - 7) == ".weight");
}

static void test_ltx_sound_rows(testing & t) {
    alike(t, "rows of 1, 24, 33 and 121 frames", std::vector<int>({ 2, 25, 35, 127 }), { mtmd_gen_image_ltx_sound_rows(1), mtmd_gen_image_ltx_sound_rows(24), mtmd_gen_image_ltx_sound_rows(33), mtmd_gen_image_ltx_sound_rows(121) });
    const auto at = mtmd_gen_image_ltx_sound_places(3); // the middles of 0 to 0.01, 0.01 to 0.05 and 0.05 to 0.09 s, of 20
    for (int i = 0; i < 3; i++) {
        const double want = std::vector<double>({ 0.005, 0.03, 0.07 })[i] / 20 * 2 - 1;
        t.assert_true("place " + std::to_string(i), std::fabs(at[3 * i] - want) < 1e-6 && at[3 * i + 1] == 0.0f);
    }
    std::vector<float> planes(2 * 128); // channel, row, tone as digits
    for (int c = 0; c < 8; c++) { for (int row = 0; row < 2; row++) { for (int tone = 0; tone < 16; tone++) { planes[(c * 2 + row) * 16 + tone] = (float) (1000 * c + 100 * row + tone); } } }
    const auto packed = mtmd_gen_image_ltx_sound_pack(planes);
    t.assert_true("a row has the tones of all channels", packed[0] == 0 && packed[17] == 1001 && packed[127] == 7015 && packed[128] == 100 && packed[255] == 7115);
    // a steady sound stays what it is, a wave of a quarter of the old rate goes on between its values
    const auto up = mtmd_gen_image_hann_up(3);
    for (int p = 0; p < 3; p++) {
        double steady = 0, wave = 0;
        for (int j = 0; j < 15; j++) { steady += up[p * 15 + j]; wave += up[p * 15 + j] * std::cos(1.5707963267948966 * (j - 7)); }
        t.assert_true("new value " + std::to_string(p) + ": " + std::to_string(steady) + ", " + std::to_string(wave), std::fabs(steady - 1) < 0.01 && std::fabs(wave - std::cos(1.5707963267948966 * p / 3)) < 0.01);
    }
}

static void test_h3(testing & t) {
    alike(t, "latent frames of 5, 22 and 56 frames", std::vector<int>({ 2, 7, 17 }), { mtmd_gen_image_h3_latent_frames(5), mtmd_gen_image_h3_latent_frames(22), mtmd_gen_image_h3_latent_frames(56) });
    t.assert_equal("steps of the sound of 56 frames", 93, mtmd_gen_image_h3_sound_steps(56));
    auto close_to = [&](const std::string & what, double want, double got) { t.assert_true(what + ": " + std::to_string(got) + ", not " + std::to_string(want), std::fabs(want - got) < 1e-5); };
    // u of the schedule gives 12 u / (1 + 11 u) for the clip and 3 u / (1 + 2 u) for the sound
    for (const double u : { 1.0, 0.5, 0.01, 0.0 }) {
        close_to("noise of the sound at " + std::to_string(u), 3 * u / (1 + 2 * u), mtmd_gen_image_h3_sound_level((float) (12 * u / (1 + 11 * u))));
    }
    // 3 rows of text, a given frame, 2 steps of sound in 2 channels, 3 latent frames of 1 x 4 tokens
    const auto at = mtmd_gen_image_h3_places(3, true, 2, 3, 1, 4);
    const size_t n = 3 + 4 + 4 + 12;
    t.assert_equal("values", 3 * n, at.size());
    auto row = [&](const std::string & what, size_t i, double time, double y, double x) {
        close_to(what + ", time", time, at[i]); close_to(what + ", row", y, at[n + i]); close_to(what + ", column", x, at[2 * n + i]);
    };
    row("text", 2, 2, 0, 0);
    row("given frame", 3 + 1, 3, 8, 0);           // side 2: columns -16, 0, 16, 32, and the one row at (0 + 0.25) * 32
    row("sound, left", 7 + 1, 4, 0, -16);
    row("sound, right", 7 + 2, 3, 0, 32);
    row("first frame", 11 + 3, 3, 8, 32);
    row("second frame", 11 + 4, 3 + 5.0 / 3, 8, -16);
    row("third frame", 11 + 8, 3 + 25.0 / 3, 8, -16);
    // a sound s and noise n: the network sees (1 - a) s + a n and answers n - s, the sampler goes straight from n to 4 s
    const float sound = 0.7f, noise = -1.3f;
    for (const float sigma : { 1.0f, 0.6f, 0.1f }) {
        const float a = mtmd_gen_image_h3_sound_level(sigma);
        std::vector<float> x = { 4 * sound + sigma * (noise - 4 * sound), 9.0f }, v = { noise - sound, 9.0f };
        mtmd_gen_image_h3_sound_in(x, 1, sigma);
        close_to("the sound that the network sees", (1 - a) * sound + a * noise, x[0]);
        mtmd_gen_image_h3_sound_out(v, x, 1, sigma);
        close_to("the way of the sampler", noise - 4 * sound, v[0]);
        t.assert_true("the clip stays", x[1] == 9.0f && v[1] == 9.0f);
    }
    for (int i = 0; i < 64; i++) {
        close_to("two tiles share a pixel", 1, mtmd_gen_image_h3_share(256 - 64 + i, 256, 0, 64) + mtmd_gen_image_h3_share(i, 256, 64, 0));
    }
    // doubled values: against the transposed convolution with a stride of 2 that the model was made with, 5 more values at each side and 15 cut off, times the stride
    std::vector<float> filter(12), values(9), full(2 * (9 + 10 - 1) + 12, 0.0f);
    for (int i = 0; i < 12; i++) { filter[i] = std::sin(1.0f + i); }
    for (int i = 0; i < 9; i++) { values[i] = std::cos(0.8f * i); }
    auto value = [&](int i) { return values[std::min(std::max(i, 0), 8)]; };
    for (int i = 0; i < 19; i++) {
        for (int k = 0; k < 12; k++) { full[2 * i + k] += 2.0f * value(i - 5) * filter[k]; }
    }
    const auto up = mtmd_gen_image_h3_up(filter);
    for (int i = 0; i < 18; i++) {
        float sum = 0.0f;
        for (int j = 0; j < 7; j++) { sum += up[i % 2 * 7 + j] * value(i / 2 + j - 3); }
        close_to("doubled value " + std::to_string(i), full[i + 15], sum);
    }
    const auto flat = mtmd_gen_image_h3_up({ 0.002f, 0.009f, -0.025f, -0.058f, 0.129f, 0.443f, 0.443f, 0.129f, -0.058f, -0.025f, 0.009f, 0.002f });
    close_to("a flat sound keeps its height", 1.0f, std::accumulate(flat.begin(), flat.begin() + 7, 0.0f));
    const auto angles = mtmd_gen_image_h3_angles(16, 16, 7);
    t.assert_equal("angles of the decoder", (size_t) 24 * (16 * 16 * 7 + 5), angles.size());
    close_to("first cell, time", (1.0 / 7 - 1) * 6.283185307, angles[0]);
    close_to("second cell, column, second speed", (3.0 / 16 - 1) * 6.283185307 * std::pow(100.0, -0.125), angles[24 + 17]);
    close_to("rows that are no cells", 0, angles.back());
    // the picture model: heads by row and column alone, a row between two of the table of times, and the output head of each step
    const auto flat_angles = mtmd_gen_image_h3_angles(16, 16, 1, false);
    t.assert_equal("angles of the picture decoder", (size_t) 16 * (16 * 16 + 5), flat_angles.size());
    close_to("first cell, row", (1.0 / 16 - 1) * 6.283185307, flat_angles[0]);
    close_to("second cell, column", (3.0 / 16 - 1) * 6.283185307, flat_angles[16 + 8]);
    const auto curve = mtmd_gen_image_h3_curve({ 0.0f, 0.3125f, 1.0f }, 5);
    alike(t, "rows of the table of times", std::vector<float>({ 1, 0, 0, 0, 0, 0, 0.75f, 0.25f, 0, 0, 0, 0, 0, 0, 1 }), curve);
    const auto & levels = mtmd_gen_image_h3_levels;
    for (int i = 0; i < 6; i++) { // its own six steps: the first head and all of one other
        std::vector<float> want(6, 0.0f);
        want[0] = want[i] = 1.0f;
        alike(t, "heads of step " + std::to_string(i), want, mtmd_gen_image_h3_heads(levels[i], levels[i + 1]));
    }
    const auto joined = mtmd_gen_image_h3_heads(levels[1], levels[3]); // two steps in one: each by its share of the way
    close_to("share of the second head", (levels[1] - levels[2]) / (levels[1] - levels[3]), joined[1]);
    close_to("both shares", 1, joined[1] + joined[2]);
    alike(t, "tiles of 864 pixels", std::vector<int>({ 0, 12, 25, 38 }), mtmd_gen_image_h3_tiles(54, 16));
    alike(t, "tiles of 480 pixels", std::vector<int>({ 0, 14 }), mtmd_gen_image_h3_tiles(30, 16));
    alike(t, "one tile", std::vector<int>({ 0 }), mtmd_gen_image_h3_tiles(16, 16));
}

static void test_tiles(testing & t) {
    t.assert_true("one tile",       mtmd_gen_image_tiles(8, 8, 2)   == std::vector<int>({ 0 }));
    t.assert_true("two",            mtmd_gen_image_tiles(10, 6, 2)  == std::vector<int>({ 0, 4 }));
    t.assert_true("the last ends",  mtmd_gen_image_tiles(11, 6, 2)  == std::vector<int>({ 0, 4, 5 }));
    for (int n = 8; n <= 60; n++) {
        for (int tile = 8; tile <= n; tile++) {
            const int overlap = tile / 4;
            std::vector<float> sum(n, 0.0f);
            for (int start : mtmd_gen_image_tiles(n, tile, overlap)) {
                for (int i = 0; i < tile; i++) {
                    const float s = mtmd_gen_image_tile_share(n, tile, overlap, start, i);
                    if (start < 0 || start + tile > n || !(s > 0.0f && s <= 1.0f)) {
                        t.assert_true("tile inside, share in (0, 1]", false);
                        return;
                    }
                    sum[start + i] += s;
                }
            }
            if (*std::min_element(sum.begin(), sum.end()) <= 0.0f) {
                t.assert_true("each cell has a tile", false);
                return;
            }
        }
    }
    // at the middle of the border both neighbours count the same
    // 832 x 480 pixels: two halves compute 1.13 times the picture, squares of side / 2 computed 2.6 times
    const auto ways = mtmd_gen_image_tile_ways(52, 30);
    t.assert_true("two tiles first", ways[0].w == 52 && ways[0].h == 17);
    for (const auto & way : ways) {
        t.assert_true("not the whole, not under 8 cells", (way.w < 52 || way.h < 30) && way.w >= 8 && way.h >= 8);
    }
    t.assert_true("too small to cut", mtmd_gen_image_tile_ways(8, 8).empty());
    t.assert_equal("left of two",  0.5f, mtmd_gen_image_tile_share(13, 8, 3, 0, 6));
    t.assert_equal("right of two", 0.5f, mtmd_gen_image_tile_share(13, 8, 3, 5, 1));
}

static void test_patchify(testing & t) {
    // two frames of 4 x 2 cells with one channel: a token takes its square row by row
    const std::vector<float> cells  = { 0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17 };
    const std::vector<float> tokens = { 0, 1, 4, 5, 2, 3, 6, 7, 10, 11, 14, 15, 12, 13, 16, 17 };
    t.assert_true("tokens", mtmd_gen_image_patchify(cells, 1, 4, 2, 2) == tokens);
    t.assert_true("and back", mtmd_gen_image_unpatchify(tokens, 1, 4, 2, 2) == cells);
    t.assert_true("channels stay together", mtmd_gen_image_patchify({ 0, 1, 2, 3, 4, 5, 6, 7 }, 2, 2, 2, 2) == std::vector<float>({ 0, 1, 2, 3, 4, 5, 6, 7 }));
    t.assert_true("patch of one cell", mtmd_gen_image_patchify(cells, 2, 4, 2, 1) == cells);
    t.assert_true("values of two kinds side by side", mtmd_gen_image_join({ 1, 2, 3, 4 }, 2, { 5, 6 }, 1) == std::vector<float>({ 1, 2, 5, 3, 4, 6 }));
}

static void test_to_rgba(testing & t) {
    const int w = 6, h = 4, n = 3, p = 2, n_colors = 3;
    std::vector<float> pixels(w * h * n * n_colors);
    std::vector<uint8_t> want(w * h * n * 4, 255), got(want.size());
    for (int f = 0; f < n; f++) {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int c = 0; c < n_colors; c++) {
                    const int v = (f * 71 + y * 31 + x * 13 + c * 5) % 256;
                    want[((f * h + y) * w + x) * 4 + c] = (uint8_t) v;
                    const int channel = (c * p + x % p) * p + y % p;
                    pixels[((f * n_colors * p * p + channel) * (h / p) + y / p) * (w / p) + x / p] = v / 127.5f - 1.0f;
                }
            }
        }
    }
    t.assert_true("finite", mtmd_gen_image_to_rgba(pixels, w, h, n, p, n_colors, got.data()));
    t.assert_true("bytes", want == got);
    pixels[0] = 7.0f;
    t.assert_true("too bright", mtmd_gen_image_to_rgba(pixels, w, h, n, p, n_colors, got.data()) && got[0] == 255);
    pixels.back() = NAN;
    const std::vector<float> glass = { -1.0f, 1.0f, 0.0f, -1.0f }; // one pixel
    uint8_t one[4], see[4];
    t.assert_true("a pixel that lets light through", mtmd_gen_image_to_rgba(glass, 1, 1, 1, 1, 4, one) && one[3] == 255 && mtmd_gen_image_to_rgba(glass, 1, 1, 1, 1, 4, see, false) && see[3] == 0 && see[1] == 255);
    t.assert_true("not a number", !mtmd_gen_image_to_rgba(pixels, w, h, n, p, n_colors, got.data()));
}

static void test_schedule(testing & t) {
    auto close_to = [&](const std::string & name, const std::vector<float> & got, const std::vector<double> & want) {
        t.assert_equal(name + ": size", want.size(), got.size());
        for (size_t i = 0; i < want.size() && i < got.size(); i++) {
            t.assert_true(name + " " + std::to_string(i), std::fabs(got[i] - want[i]) < 2e-6);
        }
    };
    // 5 u / (1 + 4 u) with u = 1, 0.75, 0.5, 0.25
    close_to("simple", mtmd_gen_image_schedule("simple", 4, 5.0f), { 1.0, 0.9375, 0.8333333, 0.625, 0.0 });
    // u = 1, 0.5005, 0.001
    close_to("discrete", mtmd_gen_image_schedule("discrete", 3, 5.0f), { 1.0, 0.8336109, 0.0049801, 0.0 });
    close_to("discrete, one step", mtmd_gen_image_schedule("discrete", 1, 5.0f), { 1.0, 0.0 });

    // every schedule falls from the highest noise level to 0 and gives the number of steps that was asked for
    for (const auto & name : mtmd_gen_image_schedule_names()) {
        for (int n : { 1, 2, 3, 4, 8, 20, 100 }) {
            const auto sigmas = mtmd_gen_image_schedule(name, n, 3.0f);
            bool falls = sigmas.size() == (size_t) n + 1;
            for (size_t i = 0; falls && i + 1 < sigmas.size(); i++) {
                falls = sigmas[i] > sigmas[i + 1];
            }
            t.assert_true(name + " falls in " + std::to_string(n) + " steps", falls);
            t.assert_true(name + " goes from 1 to 0", std::fabs(sigmas.front() - 1.0f) < 1e-6f && sigmas.back() == 0.0f);
        }
    }
    // the inverse of the beta distribution computed with scipy: beta.ppf([0.75, 0.5, 0.25], 0.6, 0.6)
    close_to("beta", mtmd_gen_image_schedule("beta", 4, 1.0f), { 1.0, 0.8244953, 0.5005, 0.1765047, 0.0 });

    // a name that nobody knows: the message lists the known ones
    auto message = [](auto f) {
        try {
            f();
        } catch (const std::exception & e) {
            return std::string(e.what());
        }
        return std::string();
    };
    const auto msg_schedule = message([] { mtmd_gen_image_schedule("none", 4, 5.0f); });
    for (const auto & name : mtmd_gen_image_schedule_names()) {
        t.assert_true("message names the scheduler " + name, msg_schedule.find(name) != std::string::npos);
    }
    const auto msg_sampler = message([] { mtmd_gen_image_sampler_get("none"); });
    for (const auto & sampler : mtmd_gen_image_samplers()) {
        t.assert_true(std::string("message names the sampler ") + sampler.name, msg_sampler.find(sampler.name) != std::string::npos);
    }

    close_to("own list", mtmd_gen_image_own_sigmas({ 1.0f, 0.5f }), { 1.0, 0.5, 0.0 });
    close_to("own list with its 0", mtmd_gen_image_own_sigmas({ 0.9f, 0.5f, 0.0f }), { 0.9, 0.5, 0.0 });
    for (const std::vector<float> & wrong : std::vector<std::vector<float>>({ {}, { 0.0f }, { 1.5f, 0.5f }, { 0.5f, 0.6f }, { 0.5f, 0.5f }, { NAN } })) {
        t.assert_true("wrong own list", !message([&] { mtmd_gen_image_own_sigmas(wrong); }).empty());
    }

    t.assert_equal("strength 1",    0,  mtmd_gen_image_first_step(20, 1.0f));
    t.assert_equal("strength 0.75", 4,  mtmd_gen_image_first_step(20, 0.75f));
    t.assert_equal("strength 0",    19, mtmd_gen_image_first_step(20, 0.0f));
}

// the way of normally distributed values from noise to a picture has a formula: with the mean m and the deviation c of the pictures
//   x(s) = (1 - s) * m + deviation(s) * z, deviation(s)^2 = ((1 - s) * c)^2 + s^2
struct normal_flow {
    double m, c;

    double deviation(double s) const { return std::sqrt((1.0 - s) * (1.0 - s) * c * c + s * s); }
    double at(double s, double z) const { return (1.0 - s) * m + deviation(s) * z; }
    double velocity(double x, double s) const {
        return -m + (x - (1.0 - s) * m) * (s - (1.0 - s) * c * c) / (deviation(s) * deviation(s));
    }
};

static mtmd_gen_image_run make_run(const std::vector<float> & sigmas, float eta, std::function<double(double, double)> velocity, int * n_calls = nullptr) {
    mtmd_gen_image_run run;
    run.sigmas  = sigmas;
    run.eta     = eta;
    run.predict = [=](const std::vector<float> & x, float sigma, int, std::vector<float> & v) {
        v.resize(x.size());
        for (size_t i = 0; i < x.size(); i++) {
            v[i] = (float) velocity(x[i], sigma);
        }
        if (n_calls) {
            (*n_calls)++;
        }
        return true;
    };
    auto n_draws = std::make_shared<uint32_t>(1);
    run.noise = [=](std::vector<float> & x) { x = mtmd_gen_image_philox(7, x.size(), (*n_draws)++); };
    return run;
}

static std::vector<float> even_sigmas(double from, double to, int n) {
    std::vector<float> res;
    for (int i = 0; i <= n; i++) {
        res.push_back((float) (from + (to - from) * i / n));
    }
    return res;
}

static void test_sampler(testing & t) {
    // how fast the error falls with the number of steps
    const std::map<std::string, int> orders = {
        { "euler", 1 }, { "euler_a", 1 }, { "heun", 2 }, { "dpm++2m", 2 }, { "unipc", 2 }, { "res_multistep", 2 },
        { "dpm2", 2 }, { "dpm++2s_a", 2 }, { "dpm++2mv2", 1 }, { "dpm++_sde", 2 }, { "dpm++2m_sde", 2 }, { "lcm", 1 }, { "tcd", 1 }, { "ddim", 1 }, { "ddim_trailing", 1 },
        { "ipndm", 2 }, { "ipndm_v", 2 }, { "deis", 2 }, { "er_sde", 2 }, { "res_2s", 2 },
    };
    const auto simple = mtmd_gen_image_schedule("simple", 5, 5.0f);
    for (const auto & sampler : mtmd_gen_image_samplers()) {
        const std::string name = sampler.name;
        t.assert_true(name + " has a known order", orders.count(name) == 1);
        const int order = orders.count(name) ? orders.at(name) : 0;

        // all pictures are the same one: any number of steps ends there, with noise too
        for (float eta : { 0.0f, sampler.eta }) {
            std::vector<float> x = { 1.0f, -2.0f, 0.25f };
            int n_calls = 0;
            t.assert_true(name + " runs", sampler.sample(x, make_run(simple, eta, [](double x, double s) { return (x - 0.5) / s; }, &n_calls)));
            for (float v : x) {
                t.assert_true(name + " ends at the only picture", std::fabs(v - 0.5f) < 2e-6f);
            }
            t.assert_true(name + " calls the model as often as the table says", n_calls <= sampler.n_calls * 5 && n_calls >= sampler.n_calls * 5 - 2 * (sampler.n_calls - 1));
        }
        // the same velocity everywhere: a straight line, only for one the weights of the uneven steps do not add up
        if (name != "dpm++2mv2") {
            std::vector<float> x = { 1.0f };
            sampler.sample(x, make_run(simple, 0.0f, [](double, double) { return 2.0; }));
            t.assert_true(name + " is exact on a straight line", std::fabs(x[0] + 1.0f) < 2e-6f);
        }

        const normal_flow flow = { 0.3, 0.5 };
        auto error = [&](int n) {
            std::vector<float> x;
            for (double z : { -2.0, -0.5, 1.0 }) {
                x.push_back((float) flow.at(0.95, z));
            }
            sampler.sample(x, make_run(even_sigmas(0.95, 0.1, n), 0.0f, [=](double x, double s) { return flow.velocity(x, s); }));
            double res = 0.0;
            for (size_t i = 0; i < x.size(); i++) {
                res = std::max(res, std::fabs(x[i] - flow.at(0.1, i == 0 ? -2.0 : i == 1 ? -0.5 : 1.0)));
            }
            return res;
        };
        // four times the steps: an error of first order falls to a fourth at best, one of second order to about a sixteenth
        const double e40 = error(40), e160 = error(160);
        t.assert_true(name + ": error " + std::to_string(e40) + " in 40 steps, " + std::to_string(e160) + " in 160, order " + std::to_string(order),
            e40 < 0.1 && e40 / e160 > (order == 1 ? 2.0 : 7.0));

        // with noise: the values keep the deviation that belongs to the noise level
        // not for the two that are made for models which jump to the picture: they lose deviation on any other model
        if (sampler.noisy && name != "lcm" && name != "tcd") {
            std::vector<float> x = mtmd_gen_image_philox(3, 20000);
            sampler.sample(x, make_run(even_sigmas(1.0, 0.3, 100), 1.0f, [=](double x, double s) { return flow.velocity(x, s); }));
            double mean = 0.0, var = 0.0;
            for (float v : x) {
                mean += v / x.size();
            }
            for (float v : x) {
                var += (v - mean) * (v - mean) / x.size();
            }
            t.assert_true(name + ": deviation " + std::to_string(std::sqrt(var)) + " for " + std::to_string(flow.deviation(0.3)), std::fabs(std::sqrt(var) / flow.deviation(0.3) - 1.0) < 0.03);
            t.assert_true(name + ": mean " + std::to_string(mean), std::fabs(mean - 0.7 * flow.m) < 0.02);
        }
    }

    // a failed prediction ends the run
    for (const auto & sampler : mtmd_gen_image_samplers()) {
        auto run = make_run(simple, sampler.eta, [](double, double) { return 0.0; });
        run.predict = [](const std::vector<float> &, float, int, std::vector<float> &) { return false; };
        std::vector<float> x = { 1.0f };
        t.assert_true(std::string(sampler.name) + " passes a failure on", !sampler.sample(x, run));
    }
}

// a VAE of the video family with few channels and random weights. older: as in Wan 2.1, single pixels go in, and what doubles the picture halves the channels
struct small_vae {
    static constexpr int n_latent = 2;

    ggml_context_ptr ctx;
    mtmd_gen_image_weights weights;
    std::mt19937 rng{ 1 };

    small_vae(bool older) {
        ggml_init_params params = { /*.mem_size =*/ 16 * 1024 * 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
        ctx.reset(ggml_init(params));
        add("latent_mean", n_latent);
        add("latent_std",  n_latent);
        conv("quant_conv", 1, 2 * n_latent, 2 * n_latent);
        conv("post_quant_conv", 1, n_latent, n_latent);
        const int down[] = { 4, 4, 8, 8, 8 }, up[] = { 8, 8, 8, 8, 4 };
        conv_time("encoder.conv_in", 3, older ? 3 : 12, down[0]);
        conv_time("decoder.conv_in", 3, n_latent, up[0]);
        for (int i = 0; i < 4; i++) {
            const std::string e = "encoder.down_blocks." + std::to_string(i), d = "decoder.up_blocks." + std::to_string(i);
            resnet(e + ".resnets.0", down[i], down[i + 1]);
            resnet(e + ".resnets.1", down[i + 1], down[i + 1]);
            resnet(d + ".resnets.0", older && i > 0 ? up[i] / 2 : up[i], up[i + 1]);
            resnet(d + ".resnets.1", up[i + 1], up[i + 1]);
            resnet(d + ".resnets.2", up[i + 1], up[i + 1]);
            if (i < 3) {
                conv(e + ".downsampler.resample.1", 3, down[i + 1], down[i + 1]);
                conv_time(e + ".downsampler.time_conv", 1, down[i + 1], down[i + 1]);
                conv(d + ".upsampler.resample.1", 3, up[i + 1], older ? up[i + 1] / 2 : up[i + 1]);
                conv_time(d + ".upsampler.time_conv", 1, up[i + 1], 2 * up[i + 1]);
            }
        }
        for (const std::string side : { "encoder", "decoder" }) {
            const std::string name = side + ".mid_block";
            resnet(name + ".resnets.0", 8, 8);
            resnet(name + ".resnets.1", 8, 8);
            add(name + ".attentions.0.norm.gamma", 8);
            conv(name + ".attentions.0.to_qkv", 1, 8, 24);
            conv(name + ".attentions.0.proj", 1, 8, 8);
        }
        add("encoder.norm_out.gamma", 8);
        add("decoder.norm_out.gamma", 4);
        conv_time("encoder.conv_out", 3, 8, 2 * n_latent);
        conv_time("decoder.conv_out", 3, 4, older ? 3 : 12);
    }

    void add(const std::string & name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx.get(), ne3 == 1 && ne2 == 1 && ne1 == 1 ? GGML_TYPE_F32 : GGML_TYPE_F16, ne0, ne1, ne2, ne3);
        std::uniform_real_distribution<float> dist(0.1f, 0.5f);
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            const float v = t->type == GGML_TYPE_F32 ? dist(rng) : dist(rng) - 0.3f;
            if (t->type == GGML_TYPE_F32) {
                ((float *) t->data)[i] = v;
            } else {
                ((ggml_fp16_t *) t->data)[i] = ggml_fp32_to_fp16(v);
            }
        }
        weights["v.gen.vae." + name] = t;
    }
    void conv(const std::string & name, int k, int n_in, int n_out) {
        add(name + ".weight", k, k, n_in, n_out);
        add(name + ".bias", n_out);
    }
    void conv_time(const std::string & name, int k, int n_in, int n_out) {
        for (int i = 0; i < 3; i++) {
            add(name + ".weight." + std::to_string(i), k, k, n_in, n_out);
        }
        add(name + ".bias", n_out);
    }
    void resnet(const std::string & name, int n_in, int n_out) {
        add(name + ".norm1.gamma", n_in);
        add(name + ".norm2.gamma", n_out);
        conv_time(name + ".conv1", 3, n_in, n_out);
        conv_time(name + ".conv2", 3, n_out, n_out);
        if (n_in != n_out) {
            conv(name + ".conv_shortcut", 1, n_in, n_out);
        }
    }

    // the clip goes through in these groups of frames (latent frames when it is decoded). to: the cell of the longer side behind the last one of each GPU, empty: one GPU
    std::vector<float> run(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<float> & inp, bool in_ram = false, const std::vector<int> & to = {}) {
        ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend.get());
        auto build = [&](mtmd_graph_wan_vae & g, int n, bool first) {
            g.make_room(std::max<size_t>(1, to.size()));
            for (int end : to) {
                g.lanes.push_back({ &weights, end });
            }
            return encode ? g.build_encode(width, height, n, first) : g.build_decode(width, height, n, first);
        };
        std::vector<ggml_context_ptr> ctx_history;
        mtmd_gen_image_history history;
        for (size_t j = 0; j < std::max<size_t>(1, to.size()); j++) {
            ctx_history.emplace_back(ggml_init({ ggml_tensor_overhead() * 256, nullptr, true }));
            history.ctx.push_back(ctx_history.back().get());
        }
        history.in_ram = in_ram;
        {
            mtmd_graph_wan_vae g(weights, &history);
            build(g, encode ? 4 : 1, false);
        }
        history.ctx.clear();
        std::vector<ggml_backend_buffer_ptr> bufs;
        for (const auto & c : ctx_history) {
            bufs.emplace_back(ggml_backend_alloc_ctx_tensors_from_buft(c.get(), buft));
            ggml_backend_buffer_clear(bufs.back().get(), 0);
        }

        size_t n_all = 0;
        for (int n : groups) {
            n_all += n;
        }
        std::vector<float> res;
        size_t i_frame = 0;
        for (size_t i = 0; i < groups.size(); i++) {
            mtmd_graph_wan_vae g(weights, &history);
            ggml_cgraph * gf = build(g, groups[i], i == 0);
            ggml_gallocr_ptr alloc(ggml_gallocr_new(buft));
            ggml_gallocr_alloc_graph(alloc.get(), gf);
            ggml_tensor * t = ggml_graph_get_tensor(gf, encode ? "inp_pixels" : "inp_latent");
            ggml_backend_tensor_set(t, inp.data() + i_frame * (inp.size() / n_all), 0, ggml_nbytes(t));
            ggml_backend_graph_compute(backend.get(), gf);
            t = ggml_graph_get_tensor(gf, "out");
            std::vector<float> part(ggml_nelements(t));
            ggml_backend_tensor_get(t, part.data(), 0, ggml_nbytes(t));
            res.insert(res.end(), part.begin(), part.end());
            i_frame += groups[i];
        }
        return res;
    }
};

static float max_diff(const std::vector<float> & a, const std::vector<float> & b, size_t n) {
    float res = 0.0f;
    for (size_t i = 0; i < n; i++) {
        res = std::max(res, std::fabs(a[i] - b[i]));
    }
    return res;
}

static void test_vae_groups(testing & t, bool older) {
    static constexpr int n_latent_frames = 4, n_frames = 13;
    const int cell = older ? 8 : 16, w = 2 * cell, h = 3 * cell;
    small_vae vae(older);
    const mtmd_graph_wan_vae sizes(vae.weights, nullptr);
    t.assert_equal("colors", 3, sizes.n_colors());
    t.assert_equal("patch", older ? 1 : 2, sizes.n_patch());
    t.assert_equal("pixels per cell", cell, sizes.n_downscale());
    t.assert_equal("shortcuts", !older, sizes.has_shortcuts());

    std::vector<float> latent = mtmd_gen_image_philox(1, (size_t) (w / cell) * (h / cell) * small_vae::n_latent * n_latent_frames);
    // the history is kept in half precision, with F32 the difference is 0
    static constexpr float tolerance = 1e-3f;
    const auto whole  = vae.run(false, w, h, { 1, 3 }, latent);
    const auto groups = vae.run(false, w, h, { 1, 1, 1, 1 }, latent);
    t.assert_equal("decoded values", (size_t) w * h * 3 * n_frames, whole.size());
    t.assert_equal("decoded values in groups", whole.size(), groups.size());
    float largest = 0.0f;
    for (float v : whole) {
        largest = std::max(largest, std::fabs(v));
    }
    t.assert_true("the frames are not empty", std::isfinite(largest) && largest > 1e-3f);
    t.assert_true("decoded in groups = decoded whole", max_diff(whole, groups, whole.size()) <= tolerance * largest);
    // the graph for a history in RAM converts it before it is stored: the same bits
    t.assert_true("history in RAM = history on the card", vae.run(false, w, h, { 1, 1, 1, 1 }, latent, /* in_ram */ true) == groups);

    // another last latent frame leaves the frames before it as they are and changes the ones it makes
    std::vector<float> other = latent;
    for (size_t i = other.size() / n_latent_frames * (n_latent_frames - 1); i < other.size(); i++) {
        other[i] += 1.0f;
    }
    const auto changed = vae.run(false, w, h, { 1, 3 }, other);
    const size_t n_before = whole.size() / n_frames * (n_frames - 4);
    t.assert_true("a later frame has no influence", max_diff(whole, changed, n_before) <= 1e-5f * largest);
    t.assert_true("it changes its own frames", max_diff(whole, changed, whole.size()) > 1e-5f * largest);
    // the one before it has
    for (size_t i = 0; i < other.size(); i++) {
        other[i] = latent[i] + (i < other.size() / n_latent_frames * 3 && i >= other.size() / n_latent_frames * 2 ? 1.0f : 0.0f);
    }
    const auto past = vae.run(false, w, h, { 1, 1, 1, 1 }, other);
    float last = 0.0f;
    for (size_t i = n_before; i < whole.size(); i++) {
        last = std::max(last, std::fabs(groups[i] - past[i]));
    }
    t.assert_true("the group before it has", last > 1e-5f * largest);

    std::vector<float> pixels = mtmd_gen_image_philox(2, (size_t) w * h * 3 * n_frames);
    const auto enc_whole  = vae.run(true, w, h, { 1, 12 }, pixels);
    const auto enc_groups = vae.run(true, w, h, { 1, 4, 4, 4 }, pixels);
    t.assert_equal("encoded values", latent.size(), enc_whole.size());
    t.assert_equal("encoded values in groups", latent.size(), enc_groups.size());
    largest = 0.0f;
    for (float v : enc_whole) {
        largest = std::max(largest, std::fabs(v));
    }
    t.assert_true("encoded in groups = encoded whole", std::isfinite(largest) && largest > 0.0f && max_diff(enc_whole, enc_groups, enc_whole.size()) <= tolerance * largest);
}

// each GPU decodes or encodes its part of every frame along the longer side: the values of the whole frame, for any number of GPUs
static void test_vae_parts(testing & t, bool older) {
    static constexpr int n_cells = 40, n_latent_frames = 3;
    small_vae vae(older);
    const int cell = older ? 8 : 16;
    const std::vector<float> all = mtmd_gen_image_philox(1, (size_t) 2 * n_cells * small_vae::n_latent * n_latent_frames);
    const std::vector<float> all_pixels = mtmd_gen_image_philox(2, (size_t) 2 * n_cells * cell * cell * 3 * 9);
    for (bool encode : { false, true }) for (bool wide : { true, false }) {
        const int w = cell * (wide ? n_cells : 2), h = cell * (wide ? 2 : n_cells);
        for (const std::vector<int> & latents : { std::vector<int>{ 1 }, { 1, 1, 1 }, { 1, 2 } }) {
            std::vector<int> groups = latents;
            for (size_t i = 1; encode && i < groups.size(); i++) {
                groups[i] *= 4; // frames of a latent one
            }
            const float tolerance = groups.size() == 1 ? 1e-5f : 1e-3f; // what a group reads from the one before it is kept in half precision
            const std::vector<float> & from = encode ? all_pixels : all;
            const std::vector<float> inp(from.begin(), groups.size() == 1 ? from.begin() + from.size() / (encode ? 9 : n_latent_frames) : from.end());
            const auto whole = vae.run(encode, w, h, groups, inp);
            float largest = 0.0f;
            for (float v : whole) {
                largest = std::max(largest, std::fabs(v));
            }
            for (const std::vector<int> & to : { std::vector<int>{ 20, 40 }, { 9, 40 }, { 13, 26, 40 }, { 1, 38, 40 }, { 8, 16, 24, 32, 40 } }) {
                for (bool in_ram : { false, true }) {
                    const auto parts = vae.run(encode, w, h, groups, inp, in_ram, to);
                    const float d = parts.size() == whole.size() ? max_diff(whole, parts, whole.size()) / largest : INFINITY;
                    std::ostringstream what;
                    what << (encode ? "encoder, " : "decoder, ") << (wide ? "wide, " : "tall, ") << groups.size() << " groups, " << to.size() << " GPUs, the first one to cell " << to[0] << (in_ram ? ", history in RAM" : "") << ": differs by " << d;
                    t.assert_true(what.str(), d <= tolerance);
                }
            }
        }
    }
}

// tensors with holes between them, one larger than what is read at once, one across its border
static void test_read_from_drive(testing & t) {
    const std::string path = "test-mtmd-gen-image.tmp";
    const std::vector<std::pair<size_t, size_t>> places = { { 70000001, 5000 }, { 33, 100 }, { 4096, 40000000 }, { 40004096, 1 }, { 67100000, 20000 } }; // offset, bytes
    std::vector<uint8_t> data(70005001);
    std::mt19937 rng(1);
    for (auto & v : data) {
        v = (uint8_t) rng();
    }
    FILE * f = ggml_fopen(path.c_str(), "wb");
    t.assert_true("file written", f && fwrite(data.data(), 1, data.size(), f) == data.size());
    fclose(f);

    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * places.size(), nullptr, true }));
    std::vector<std::pair<ggml_tensor *, size_t>> tensors;
    for (const auto & p : places) {
        tensors.emplace_back(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, p.second), p.first);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    mtmd_read_from_drive(path, tensors, ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    for (const auto & [tensor, offset] : tensors) {
        t.assert_true("bytes from " + std::to_string(offset), std::memcmp(tensor->data, data.data() + offset, ggml_nbytes(tensor)) == 0);
    }
    // each tensor on the grid of the file: whole sectors straight into place, the bytes around a tensor stay
    std::vector<uint8_t> room(data.size() + 8192 * places.size(), 0xAA);
    uint8_t * at = (uint8_t *) GGML_PAD((uintptr_t) room.data(), 4096);
    ggml_backend_buffer_ptr whole(ggml_backend_cpu_buffer_from_ptr(at, room.data() + room.size() - at));
    ggml_context_ptr ctx_grid(ggml_init({ ggml_tensor_overhead() * places.size(), nullptr, true }));
    std::vector<std::pair<ggml_tensor *, size_t>> grid;
    for (const auto & p : places) {
        grid.emplace_back(ggml_new_tensor_1d(ctx_grid.get(), GGML_TYPE_I8, p.second), p.first);
        grid.back().first->buffer = whole.get();
        grid.back().first->data   = at + p.first % 4096;
        at = (uint8_t *) GGML_PAD((uintptr_t) at + p.first % 4096 + p.second + 1, 4096);
    }
    mtmd_read_from_drive(path, grid, ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    for (const auto & [tensor, offset] : grid) {
        const uint8_t * d = (const uint8_t *) tensor->data;
        t.assert_true("in place, bytes from " + std::to_string(offset), std::memcmp(d, data.data() + offset, ggml_nbytes(tensor)) == 0 && d[ggml_nbytes(tensor)] == 0xAA &&
            (offset % 4096 == 0 || d[-1] == 0xAA));
    }
    std::remove(path.c_str());
    bool thrown = false;
    try {
        mtmd_read_from_drive(path, tensors, ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("a missing file is an error", thrown);
}

// what the middle of the network added is taken again only while its estimated change is small
static void test_step_reuse(testing & t) {
    mtmd_step_reuse r;
    using rows = std::vector<float>;
    auto computed = [&](rows input, rows out) { r.computed(input, out); };
    const rows a = { 1.0f, 1.0f }, b = { 1.1f, 1.1f }, close_to = { 1.11f, 1.11f }, far_off = { 1.5f, 1.5f };
    t.assert_true("nothing is known before the first step", std::isinf(r.error(a)));
    computed(a, { 11.0f, 11.0f }); // it adds 10
    t.assert_true("one step does not show how the middle follows", std::isinf(r.error(a)));
    computed(b, { 13.1f, 13.1f }); // it adds 12: its input moved by 1/11, what it adds by 1/6
    t.assert_true("the same input", r.error(b) == 0.0);
    t.assert_true("an error in proportion", std::fabs(r.error(close_to) - (0.01 / 1.11) * (1.0 / 6.0) / (1.0 / 11.0)) < 1e-5);
    t.assert_true("grows with the distance from the last computed step", r.error(far_off) > r.error(close_to));
    rows out;
    r.take(far_off, out);
    t.assert_true("what it added then is added to the new rows", out.size() == 2 && std::fabs(out[0] - 13.5f) < 1e-5f && r.n_reused == 1);
    t.assert_true("another number of tokens", std::isinf(r.error({ 1.0f })));
    computed({ 1.0f }, { 1.0f });
    t.assert_true("starts again behind it", std::isinf(r.error({ 1.0f })));
    r.adds = false;
    r.take({ 5.0f }, out);
    t.assert_true("a result that is not added is taken as it is", out == rows({ 1.0f }));
    t.assert_equal("10 percent without the switch", 0.10, mtmd_step_reuse_allowed(10));
    t.assert_equal("nothing in fewer than 10 steps", 0.0, mtmd_step_reuse_allowed(9));

    mtmd_middle_gauge g;
    t.assert_true("the layers were never computed", !g.known() && std::isinf(g.expected()));
    g.computed(NAN, NAN); // nothing was kept yet
    t.assert_true("one step does not show how they follow", g.known() && std::isinf(g.error(0.1)));
    g.computed(0.10, 0.20);
    t.assert_true("the next step moves like the last one", std::fabs(g.error(0.05) - 0.10) < 1e-12 && std::fabs(g.expected() - 0.20) < 1e-12);
    g.taken();
    t.assert_true("the distance to the kept step grows", std::fabs(g.expected() - 0.40) < 1e-12 && g.n_taken == 1);
    g.computed(0.30, 0.30);
    t.assert_true("over two steps", std::fabs(g.per_step - 0.15) < 1e-12 && std::fabs(g.expected() - 0.15) < 1e-12 && g.n_steps == 4);
}

struct small_tensor { const char * name; std::vector<int64_t> ne; ggml_type type = GGML_TYPE_F32; };

static bool write_gguf(const std::string & path, const char * arch, const std::vector<small_tensor> & tensors, float add) {
    ggml_context_ptr ctx(ggml_init({ 1 << 22, nullptr, false }));
    gguf_context_ptr g(gguf_init_empty());
    gguf_set_val_str(g.get(), "general.architecture", arch);
    for (const auto & s : tensors) {
        ggml_tensor * x = ggml_new_tensor(ctx.get(), s.type, (int) s.ne.size(), s.ne.data());
        ggml_set_name(x, s.name);
        for (int64_t i = 0; i < ggml_nelements(x); i++) {
            if (s.type == GGML_TYPE_BF16) { ((ggml_bf16_t *) x->data)[i] = ggml_fp32_to_bf16((float) i + add); } else if (s.type == GGML_TYPE_F32) { ((float *) x->data)[i] = (float) i + add; }
        }
        if (ggml_is_quantized(s.type)) {
            std::vector<float> v(ggml_nelements(x));
            for (size_t i = 0; i < v.size(); i++) { v[i] = (float) i + add; }
            ggml_quantize_chunk(s.type, v.data(), x->data, 0, ggml_nrows(x), x->ne[0], nullptr);
        }
        gguf_add_tensor(g.get(), x);
    }
    return gguf_write_to_file(g.get(), path.c_str(), false);
}

// a file as others publish it: the library itself does not write a name that a tensor cannot hold
static bool write_long_names(const std::string & path, const std::vector<small_tensor> & tensors) {
    std::string head = "GGUF", data;
    auto put = [&](auto v) { head.append((const char *) &v, sizeof(v)); };
    put((uint32_t) 3); put((int64_t) tensors.size()); put((int64_t) 0);
    for (const auto & x : tensors) {
        put((uint64_t) std::strlen(x.name));
        head += x.name;
        put((uint32_t) x.ne.size());
        size_t n = 1;
        for (int64_t d : x.ne) { put((uint64_t) d); n *= d; }
        put((uint32_t) GGML_TYPE_F32);
        put((uint64_t) data.size());
        for (size_t i = 0; i < n; i++) { const float v = (float) (i % 100); data.append((const char *) &v, 4); }
        data.resize(GGML_PAD(data.size(), GGUF_DEFAULT_ALIGNMENT));
    }
    head.resize(GGML_PAD(head.size(), GGUF_DEFAULT_ALIGNMENT));
    FILE * f = ggml_fopen(path.c_str(), "wb");
    const bool ok = f && fwrite(head.data(), head.size(), 1, f) == 1 && fwrite(data.data(), data.size(), 1, f) == 1;
    if (f) {
        fclose(f);
    }
    return ok;
}

static bool write_safetensors(const std::string & path, const std::string & header, const std::vector<float> & data) {
    const uint64_t n = header.size();
    FILE * f = ggml_fopen(path.c_str(), "wb");
    const bool ok = f && fwrite(&n, 8, 1, f) == 1 && fwrite(header.data(), n, 1, f) == 1 && fwrite(data.data(), 4 * data.size(), 1, f) == 1;
    if (f) {
        fclose(f);
    }
    return ok;
}

static std::vector<float> values_of(const mtmd_parts & parts, const std::string & name) {
    ggml_tensor * m = ggml_get_tensor(parts.meta.get(), mtmd_tensor_name(name).c_str());
    if (!m) {
        return {};
    }
    ggml_context_ptr ctx(ggml_init({ ggml_nbytes(m) + 2 * ggml_tensor_overhead(), nullptr, false }));
    ggml_tensor * x = ggml_dup_tensor(ctx.get(), m);
    ggml_backend_buffer_ptr buf(ggml_backend_cpu_buffer_from_ptr(ggml_get_mem_buffer(ctx.get()), ggml_get_mem_size(ctx.get())));
    x->buffer = buf.get();
    parts.read({ { x, parts.offsets.at(name) } }, ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    std::vector<float> res(ggml_nelements(x));
    if (x->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) x->data, res.data(), res.size());
    } else if (ggml_is_quantized(x->type)) {
        ggml_get_type_traits(x->type)->to_float(x->data, res.data(), res.size());
    } else {
        std::memcpy(res.data(), x->data, ggml_nbytes(x));
    }
    return res;
}

// what is read ahead: every tensor with its values, and nothing that no tensor uses. slack: bytes beyond the tensors, without the page that each piece may lose
static bool pieces_right(const mtmd_parts & parts, size_t slack) {
    const auto pieces = parts.pieces();
    size_t n_weights = 0;
    std::vector<uint8_t> room(pieces.back().to + pieces.back().size + 4096);
    uint8_t * base = (uint8_t *) GGML_PAD((uintptr_t) room.data(), 4096);
    ggml_backend_buffer_ptr buf(ggml_backend_cpu_buffer_from_ptr(base, room.size() - (base - room.data())));
    ggml_context_ptr ctx(ggml_init({ (pieces.size() + 1) * ggml_tensor_overhead(), nullptr, true }));
    std::vector<std::pair<ggml_tensor *, size_t>> all;
    for (size_t i = 0; i < pieces.size(); i++) {
        const auto & p = pieces[i];
        if (p.to % 4096 != p.at % 4096 || (i > 0 && p.to < pieces[i - 1].to + pieces[i - 1].size)) { return false; }
        ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, p.size);
        x->buffer = buf.get();
        x->data   = base + p.to;
        all.emplace_back(x, p.at);
    }
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    parts.read(all, cpu);
    for (ggml_tensor * m = ggml_get_first_tensor(parts.meta.get()); m; m = ggml_get_next_tensor(parts.meta.get(), m)) {
        const size_t at = parts.offsets.at(m->name), n = ggml_nbytes(m);
        n_weights += n;
        const auto p = std::find_if(pieces.begin(), pieces.end(), [&](const auto & q) { return q.at <= at && at + n <= q.at + q.size; });
        if (p == pieces.end()) { return false; }
        ggml_context_ptr one(ggml_init({ n + 2 * ggml_tensor_overhead() + 64, nullptr, false }));
        ggml_tensor * x = ggml_dup_tensor(one.get(), m);
        ggml_backend_buffer_ptr own(ggml_backend_cpu_buffer_from_ptr(ggml_get_mem_buffer(one.get()), ggml_get_mem_size(one.get())));
        x->buffer = own.get();
        parts.read({ { x, at } }, cpu);
        if (std::memcmp(x->data, base + p->to + (at - p->at), n) != 0) { return false; }
    }
    return pieces.back().to + pieces.back().size <= n_weights + 4096 * pieces.size() + slack;
}

static bool parts_refused(const std::string & list) {
    try {
        mtmd_parts_open(list);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

// FLUX.2 klein as it is published: its network, and a VAE that holds the statistics of the latent as a mean and a variance
static void test_separate_files_flux(testing & t) {
    const std::string net = "test-mtmd-parts-flux.gguf", vae = "test-mtmd-parts-flux.safetensors";
    std::vector<small_tensor> tensors = {
        { "img_in.weight", { 16, 256 }, GGML_TYPE_BF16 }, { "txt_in.weight", { 24, 256 } }, { "double_stream_modulation_img.lin.weight", { 256, 4 } },
        { "double_blocks.0.img_attn.qkv.weight", { 256, 4 } }, { "double_blocks.0.img_attn.norm.key_norm.scale", { 128 } }, { "double_blocks.0.img_mlp.2.weight", { 96, 256 } },
        { "single_blocks.0.linear1.weight", { 256, 4 } }, { "single_blocks.1.linear1.weight", { 256, 4 } },
    };
    std::vector<float> data(4 + 4 + 2 + 4);
    for (size_t i = 0; i < data.size(); i++) {
        data[i] = (float) i;
    }
    t.assert_true("files written", write_gguf(net, "flux", tensors, 0.0f) && write_safetensors(vae,
        R"({"bn.running_mean":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"bn.running_var":{"dtype":"F32","shape":[4],"data_offsets":[16,32]},)"
        R"("bn.num_batches_tracked":{"dtype":"I64","shape":[],"data_offsets":[32,40]},"decoder.conv_in.weight":{"dtype":"F32","shape":[2,2,1,1],"data_offsets":[40,56]}})", data));
    {
        const auto parts = mtmd_parts_open(net + "," + vae);
        auto setting = [&](const char * key) { return gguf_get_val_u32(parts.gguf.get(), gguf_find_key(parts.gguf.get(), key)); };
        t.assert_equal("kind", std::string("flux2"), std::string(gguf_get_val_str(parts.gguf.get(), gguf_find_key(parts.gguf.get(), "clip.gen.image.projector_type"))));
        t.assert_equal("layers of both kinds", 3u, setting("clip.gen.image.block_count"));
        t.assert_equal("width", 256u, setting("clip.gen.image.embedding_length"));
        t.assert_equal("heads", 2u, setting("clip.gen.image.attention.head_count"));
        t.assert_equal("width of the prompt's rows", 24u, setting("clip.gen.image.projection_dim"));
        t.assert_equal("steps", 4u, setting("clip.gen.image.sampling.steps"));
        const auto in = values_of(parts, "v.gen.dit.img_in.weight"), mean = values_of(parts, "v.gen.vae.latent_mean"), std = values_of(parts, "v.gen.vae.latent_std");
        t.assert_true("a BF16 matrix arrives in F16", in.size() == 16 * 256 && in[3] == 3.0f && in[1024] == 1024.0f && ggml_get_tensor(parts.meta.get(), "v.gen.dit.img_in.weight")->type == GGML_TYPE_F16);
        t.assert_true("mean of the latent", mean == std::vector<float>({ 0, 1, 2, 3 }));
        t.assert_true("its deviation, from the variance", std.size() == 4 && std::fabs(std[0] - std::sqrt(4.0001f)) < 1e-6f && std::fabs(std[3] - std::sqrt(7.0001f)) < 1e-6f);
        t.assert_true("the counter is left out", !ggml_get_tensor(parts.meta.get(), "v.gen.vae.bn.num_batches_tracked"));
    }
    tensors.push_back({ "guidance_in.in_layer.weight", { 256, 4 } });
    t.assert_true("FLUX.2 dev is refused", write_gguf(net, "flux", tensors, 0.0f) && parts_refused(net + "," + vae));
    std::remove(net.c_str());
    std::remove(vae.c_str());
}

static void test_separate_files_flux3(testing & t) {
    const std::string net = "test-mtmd-parts-flux3.gguf", vae = "test-mtmd-parts-flux3.safetensors";
    std::vector<small_tensor> tensors = {
        { "emb_in.image.weight", { 4, 256 }, GGML_TYPE_BF16 }, { "emb_in.image_cond.weight", { 4, 256 } }, { "txt_in.weight", { 24, 256 } }, { "ref_time_in.in_layer.weight", { 256, 4 } },
        { "txt_mode_blocks.0.attn_out.weight", { 256, 4 } }, { "txt_mode_blocks.1.attn_out.weight", { 256, 4 } }, { "content_mode_blocks.image.0.attn_out.weight", { 256, 4 } },
        { "content_mode_blocks.image_cond.0.attn_out.weight", { 256, 4 } }, { "single_blocks.0.mlp_out.weight", { 96, 256 } }, { "single_blocks.0.norm.key_norm.scale", { 128 } },
    };
    t.assert_true("files written", write_gguf(net, "flux", tensors, 0.0f) && write_safetensors(vae,
        R"({"bn.running_mean":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"bn.running_var":{"dtype":"F32","shape":[4],"data_offsets":[16,32]}})", std::vector<float>(8, 1.0f)));
    {
        const auto parts = mtmd_parts_open(net + "," + vae);
        auto setting = [&](const char * key) { return gguf_get_val_u32(parts.gguf.get(), gguf_find_key(parts.gguf.get(), key)); };
        t.assert_equal("kind", std::string("flux2"), std::string(gguf_get_val_str(parts.gguf.get(), gguf_find_key(parts.gguf.get(), "clip.gen.image.projector_type"))));
        t.assert_equal("layers of both kinds", 3u, setting("clip.gen.image.block_count"));
        t.assert_equal("width", 256u, setting("clip.gen.image.embedding_length"));
        t.assert_equal("heads", 2u, setting("clip.gen.image.attention.head_count"));
        t.assert_equal("inner width", 96u, setting("clip.gen.image.feed_forward_length"));
        t.assert_equal("steps", 16u, setting("clip.gen.image.sampling.steps"));
        t.assert_true("what reads given pictures is there", ggml_get_tensor(parts.meta.get(), "v.gen.dit.emb_in.image_cond.weight") && ggml_get_tensor(parts.meta.get(), "v.gen.dit.content_mode_blocks.image_cond.0.attn_out.weight"));
    }
    tensors.erase(tensors.begin() + 3);
    t.assert_true("the model that is not distilled is refused", write_gguf(net, "flux", tensors, 0.0f) && parts_refused(net + "," + vae));
    std::remove(net.c_str());
    std::remove(vae.c_str());
}

static void test_separate_files_ideogram(testing & t) {
    const std::string net = "test-mtmd-parts-ideogram.gguf", vae = "test-mtmd-parts-ideogram.safetensors";
    std::vector<small_tensor> tensors = {
        { "input_proj.weight", { 128, 512 }, GGML_TYPE_BF16 }, { "input_proj.bias", { 512 }, GGML_TYPE_BF16 }, { "embed_image_indicator.weight", { 512, 2 }, GGML_TYPE_BF16 }, { "llm_cond_proj.weight", { 104, 512 } },
        { "layers.0.attention.qkv.weight", { 512, 1536 }, GGML_TYPE_Q8_0 }, { "layers.0.attention.norm_q.weight", { 256 } }, { "layers.0.feed_forward.w1.weight", { 512, 96 } },
        { "ref_latent_proj.weight", { 512, 512 } }, { "reference_latent_indicator.weight", { 512, 2 }, GGML_TYPE_BF16 },
    };
    t.assert_true("files written", write_gguf(net, "", tensors, 0.0f) && write_safetensors(vae,
        R"({"bn.running_mean":{"dtype":"F32","shape":[128],"data_offsets":[0,512]},"bn.running_var":{"dtype":"F32","shape":[128],"data_offsets":[512,1024]}})", std::vector<float>(256, 1.0f)));
    t.assert_true("its file is a network, not a text model", mtmd_file_kind_of(net) == MTMD_FILE_NETWORK);
    {
        const auto parts = mtmd_parts_open(net + "," + vae);
        auto setting = [&](const char * key) { return gguf_get_val_u32(parts.gguf.get(), gguf_find_key(parts.gguf.get(), key)); };
        t.assert_equal("kind", std::string("ideogram4"), std::string(gguf_get_val_str(parts.gguf.get(), gguf_find_key(parts.gguf.get(), "clip.gen.image.projector_type"))));
        t.assert_equal("heads", 2u, setting("clip.gen.image.attention.head_count"));
        t.assert_equal("steps", 12u, setting("clip.gen.image.sampling.steps"));
        t.assert_equal("width of the text", 104u, setting("clip.gen.image.projection_dim"));
        const ggml_tensor * of_kind = ggml_get_tensor(parts.meta.get(), "v.gen.dit.embed_image_indicator.weight");
        t.assert_true("what is added to the rows is exact", of_kind && of_kind->type == GGML_TYPE_F32);
        t.assert_true("what reads given pictures is there", ggml_get_tensor(parts.meta.get(), "v.gen.dit.ref_latent_proj.weight"));
        const auto & mean = parts.converted.at(parts.offsets.at("v.gen.vae.latent_mean")).values, & width = parts.converted.at(parts.offsets.at("v.gen.vae.latent_std")).values;
        t.assert_true("its own statistics of the latent, not those of the file", mean.size() == 128 && mean[0] == 0.01984364f && width.size() == 128 && width[127] == 1.68533454f);
    }
    tensors.pop_back();
    t.assert_true("Ideogram 4 is refused", write_gguf(net, "", tensors, 0.0f) && parts_refused(net + "," + vae));
    std::remove(net.c_str());
    std::remove(vae.c_str());
}

static void test_separate_files_z_image(testing & t) {
    const std::string net = "test-mtmd-parts-z-image-turbo.gguf", base = "test-mtmd-parts-z-image.gguf", vae = "test-mtmd-parts-z-image.safetensors";
    std::vector<small_tensor> tensors = {
        { "cap_pad_token", { 256 }, GGML_TYPE_BF16 }, { "x_pad_token", { 256 } }, { "x_embedder.weight", { 64, 256 } }, { "cap_embedder.1.weight", { 40, 256 } },
        { "layers.0.attention.q_norm.weight", { 128 } }, { "layers.0.feed_forward.w1.weight", { 256, 96 } }, { "layers.0.attention.qkv.weight", { 256, 768 }, GGML_TYPE_Q8_0 },
    };
    t.assert_true("files written", write_gguf(net, "", tensors, 0.0f) && write_gguf(base, "", tensors, 0.0f) && write_safetensors(vae,
        R"({"decoder.conv_in.weight":{"dtype":"F32","shape":[2,16,1,1],"data_offsets":[0,128]}})", std::vector<float>(32, 1.0f)));
    t.assert_true("its file is a network, not a text model", mtmd_file_kind_of(net) == MTMD_FILE_NETWORK);
    for (const bool turbo : { true, false }) {
        const auto parts = mtmd_parts_open((turbo ? net : base) + "," + vae);
        auto key = [&](const char * name) { return gguf_find_key(parts.gguf.get(), name); };
        t.assert_equal("kind", std::string("z_image"), std::string(gguf_get_val_str(parts.gguf.get(), key("clip.gen.image.projector_type"))));
        t.assert_equal("heads", 2u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.attention.head_count")));
        t.assert_equal("width of the text", 40u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.projection_dim")));
        t.assert_equal("steps, by the name of the file", turbo ? 8u : 50u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.sampling.steps")));
        t.assert_true("guidance, by the name of the file", gguf_get_val_f32(parts.gguf.get(), key("clip.gen.image.sampling.cfg_scale")) == (turbo ? 1.0f : 4.0f));
        const ggml_tensor * padding = ggml_get_tensor(parts.meta.get(), "v.gen.dit.cap_pad_token");
        t.assert_true("what is added to the rows is exact", padding && padding->type == GGML_TYPE_F32);
        const auto & mean = parts.converted.at(parts.offsets.at("v.gen.vae.latent_mean")).values, & width = parts.converted.at(parts.offsets.at("v.gen.vae.latent_std")).values;
        t.assert_true("statistics of the latent, which no file holds", mean == std::vector<float>(16, 0.1159f) && width == std::vector<float>(16, 1.0f / 0.3611f));
    }
    tensors.pop_back();
    t.assert_true("a file with its matrices apart is refused", write_gguf(net, "", tensors, 0.0f) && parts_refused(net + "," + vae));
    for (const auto & path : { net, base, vae }) { std::remove(path.c_str()); }
}

static void test_separate_files_ming(testing & t) {
    const std::string net = "test-mtmd-parts-ming.gguf", text = "test-mtmd-parts-ming-text.gguf", vae = "test-mtmd-parts-ming.safetensors";
    const std::vector<small_tensor> tensors = {
        { "x_embedder.weight", { 64, 256 } }, { "cap_embedder.1.weight", { 40, 256 } }, { "layers.0.attention.q_norm.weight", { 128 } }, { "layers.0.feed_forward.w1.weight", { 256, 96 } },
        { "layers.0.attention.qkv.weight", { 256, 768 }, GGML_TYPE_Q8_0 },
    };
    const std::vector<small_tensor> words = { { "proj_directvlm.1.weight", { 96, 256 } }, { "query_tokens", { 32, 256 } }, { "tokenizer_json", { 5 }, GGML_TYPE_I8 }, { "vision.blocks.0.weight", { 32 } } };
    t.assert_true("files written", write_gguf(net, "lumina2", tensors, 0.0f) && write_gguf(text, "t5encoder", words, 0.0f) && write_safetensors(vae,
        R"({"conv2.weight":{"dtype":"F32","shape":[16,16,1,1,1],"data_offsets":[0,1024]}})", std::vector<float>(256, 1.0f)));
    t.assert_true("its text encoder is no text model", mtmd_file_kind_of(net) == MTMD_FILE_NETWORK && mtmd_file_kind_of(text) == MTMD_FILE_OWN_TEXT);
    const std::string list = text + "," + net + "," + vae;
    const auto given = mtmd_models_sort(list);
    t.assert_true("all of its files go to the picture model", given.text.empty() && given.own_text && given.media == list);
    const auto parts = mtmd_parts_open(list);
    auto key = [&](const char * name) { return gguf_find_key(parts.gguf.get(), name); };
    t.assert_equal("the width of its rows is that of the network", 256u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.projection_dim")));
    t.assert_equal("steps", 11u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.sampling.steps")));
    t.assert_true("its tokenizer is beside the weights", parts.tokenizer_json.size() == 5 && !ggml_get_tensor(parts.meta.get(), "v.gen.text.tokenizer_json"));
    t.assert_true("its eyes stay in the file", ggml_get_tensor(parts.meta.get(), "v.gen.text.query_tokens") && !ggml_get_tensor(parts.meta.get(), "v.gen.text.vision.blocks.0.weight"));
    t.assert_true("the scale of the latent", parts.converted.at(parts.offsets.at("v.gen.vae.latent_std")).values == std::vector<float>(16, 1.0f / 8.0064f));
    t.assert_true("without its text encoder it is refused", parts_refused(net + "," + vae));
    for (const auto & path : { net, text, vae }) { std::remove(path.c_str()); }
}

static void test_separate_files_moss_image(testing & t) {
    const std::string net = "test-mtmd-parts-moss-image.gguf", vae = "test-mtmd-parts-moss-image.safetensors";
    std::vector<small_tensor> tensors = {
        { "video_head_modulation.weight", { 256, 512 } }, { "video_embedder.weight", { 128, 256 }, GGML_TYPE_BF16 }, { "video_embedder.bias", { 256 }, GGML_TYPE_BF16 }, { "text_embedder.proj.weight", { 40, 256 } },
        { "rope.bands", { 16 } }, { "layers.0.q_norm.weight", { 128 } }, { "layers.0.proj.ffn_down.weight", { 96, 256 } }, { "layers.1.proj.ffn_down.weight", { 96, 256 } }, { "layers.0.proj.qkv.weight", { 256, 768 }, GGML_TYPE_Q8_0 },
    };
    t.assert_true("files written", write_gguf(net, "", tensors, 0.0f) && write_safetensors(vae,
        R"({"bn.running_mean":{"dtype":"F32","shape":[128],"data_offsets":[0,512]},"bn.running_var":{"dtype":"F32","shape":[128],"data_offsets":[512,1024]}})", std::vector<float>(256, 4.0f)));
    t.assert_true("its file is a network, not a text model", mtmd_file_kind_of(net) == MTMD_FILE_NETWORK);
    const auto parts = mtmd_parts_open(net + "," + vae);
    auto key = [&](const char * name) { return gguf_find_key(parts.gguf.get(), name); };
    t.assert_equal("kind", std::string("moss_image"), std::string(gguf_get_val_str(parts.gguf.get(), key("clip.gen.image.projector_type"))));
    t.assert_equal("heads", 2u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.attention.head_count")));
    t.assert_equal("layers", 2u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.block_count")));
    t.assert_equal("width of the text", 40u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.projection_dim")));
    const ggml_tensor * added = ggml_get_tensor(parts.meta.get(), "v.gen.dit.video_embedder.bias");
    t.assert_true("what is added to the rows is exact", added && added->type == GGML_TYPE_F32);
    t.assert_true("its table of angles stays in the file", ggml_get_tensor(parts.meta.get(), "v.gen.dit.rope.bands") == nullptr);
    tensors.pop_back();
    t.assert_true("a file with its matrices apart is refused", write_gguf(net, "", tensors, 0.0f) && parts_refused(net + "," + vae));
    for (const auto & path : { net, vae }) { std::remove(path.c_str()); }
}

// MAGI 2 comes in many files that the first one brings: matrices for each kind of rows and for each head of the experts
static void test_separate_files_magi(testing & t) {
    const std::string first = "test-mtmd-parts-magi-00001-of-00002.safetensors", second = "test-mtmd-parts-magi-00002-of-00002.safetensors", vae = "test-mtmd-parts-magi-vae.safetensors";
    struct piece { std::string name, type; std::vector<int64_t> shape; };
    auto write = [](const std::string & path, const std::vector<piece> & pieces) { // each value is its number in its tensor
        std::string header;
        std::vector<float> data;
        for (const auto & [name, type, shape] : pieces) {
            size_t n = 1;
            std::string sizes;
            for (int64_t d : shape) { n *= d; sizes += (sizes.empty() ? "" : ",") + std::to_string(d); }
            n = type == "F32" ? n : n / 4;
            header += (header.empty() ? "{\"" : ",\"") + name + "\":{\"dtype\":\"" + type + "\",\"shape\":[" + sizes + "],\"data_offsets\":[" + std::to_string(4 * data.size()) + "," + std::to_string(4 * (data.size() + n)) + "]}";
            for (size_t i = 0; i < n; i++) { data.push_back((float) i); }
        }
        return write_safetensors(path, header + "}", data);
    };
    const std::string dense = "block.layers.0.mlp.gate_up_proj", experts = "block.layers.1.mlp.moe_mlp.";
    std::vector<piece> layers = {
        { dense + ".weight", "U8", { 384, 32 } }, { dense + ".weight_scale", "F8_E4M3", { 384, 4 } }, { dense + ".weight_scale_2", "F32", {} }, { "block.layers.0.attention.q_norm.weight", "F32", { 384 } },
        { experts + "router.weight", "F32", { 32, 64 } }, { experts + "W_down.weight", "U8", { 32, 128, 32 } }, { experts + "W_down.weight_scale", "F8_E4M3", { 32, 128, 4 } }, { experts + "W_down.weight_scale_2", "F32", { 32 } },
    };
    t.assert_true("files written", write(first, { { "pre_adapter.video_embedder.weight", "F32", { 256, 48 } }, { "pre_adapter.text_embedder.weight", "F32", { 256, 40 } } }) && write(second, layers) &&
        write(vae, { { "conv2.weight", "F32", { 48, 48, 1, 1, 1 } } }));
    t.assert_true("its first file is a network", mtmd_file_kind_of(first) == MTMD_FILE_NETWORK);
    const std::string list = first + "," + vae;
    {
        const auto parts = mtmd_parts_open(list);
        auto key = [&](const char * name) { return gguf_find_key(parts.gguf.get(), name); };
        auto has = [&](const std::string & name, std::vector<int64_t> ne, ggml_type type) {
            const ggml_tensor * x = ggml_get_tensor(parts.meta.get(), mtmd_tensor_name("v.gen.dit." + name).c_str());
            return x && x->type == type && std::vector<int64_t>(x->ne, x->ne + ne.size()) == ne && ggml_nelements(x) == std::accumulate(ne.begin(), ne.end(), (int64_t) 1, std::multiplies<int64_t>());
        };
        t.assert_equal("kind", std::string("magi_2"), std::string(gguf_get_val_str(parts.gguf.get(), key("clip.gen.image.projector_type"))));
        t.assert_equal("width of one stream", 64u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.embedding_length")));
        t.assert_equal("layers of all files", 2u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.block_count")));
        t.assert_equal("width of the text", 40u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.projection_dim")));
        t.assert_true("a matrix for each kind of rows", has(dense + ".0.weight", { 64, 128 }, GGML_TYPE_NVFP4) && has(dense + ".2.weight", { 64, 128 }, GGML_TYPE_NVFP4) && has(dense + ".2.scale", { 1 }, GGML_TYPE_F32));
        t.assert_true("matrices for each head", has(experts + "15.W_down.weight", { 64, 128, 2 }, GGML_TYPE_NVFP4) && has(experts + "15.router.weight", { 64, 2 }, GGML_TYPE_F32) && !has(experts + "16.router.weight", { 64, 2 }, GGML_TYPE_F32));
        t.assert_true("the scales of a head are its own", values_of(parts, "v.gen.dit." + experts + "3.W_down.scale") == std::vector<float>{ 6.0f, 7.0f });
        t.assert_true("so is its router", values_of(parts, "v.gen.dit." + experts + "3.router.weight").front() == 3 * 2 * 64);
        t.assert_true("the norm of the third kind", values_of(parts, "v.gen.dit.block.layers.0.attention.q_norm.2.weight").front() == 256.0f);
    }
    layers.erase(layers.begin() + 1);
    t.assert_true("a matrix without its scales is refused", write(second, layers) && parts_refused(list));
    std::remove(second.c_str());
    t.assert_true("a missing file is named", parts_refused(list));
    for (const auto & path : { first, vae }) { std::remove(path.c_str()); }
}

static void test_separate_files_kandinsky_sr(testing & t) {
    const std::string net = "test-mtmd-parts-kandinsky-sr.safetensors", vae = "test-mtmd-parts-kandinsky-sr-vae.safetensors";
    auto write = [](const std::string & path, const std::string & about, const std::vector<std::pair<std::string, std::vector<int64_t>>> & tensors) {
        std::string header = about;
        size_t n = 0;
        for (const auto & [name, shape] : tensors) {
            size_t size = 1;
            std::string sizes;
            for (int64_t d : shape) { size *= d; sizes += (sizes.empty() ? "" : ",") + std::to_string(d); }
            header += (header.empty() ? "{\"" : ",\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + sizes + "],\"data_offsets\":[" + std::to_string(4 * n) + "," + std::to_string(4 * (n + size)) + "]}";
            n += size;
        }
        return write_safetensors(path, header + "}", std::vector<float>(n, 1.0f));
    };
    const std::string block = "visual_transformer_blocks.0.", about = R"({"__metadata__":{"config":"{\"baked_timesteps\": [0.15, 0.244]}"})";
    std::vector<std::pair<std::string, std::vector<int64_t>>> tensors = { { block + "xattn_bias_table", { 2, 32 } }, { block + "self_attention.to_query.weight", { 256, 32 } },
        { block + "self_attention.to_query.bias", { 256 } }, { block + "feed_forward.in_layer.weight", { 64, 32 } }, { block + "visual_modulation_table", { 2, 192 } } };
    t.assert_true("files written", write(net, about, tensors) && write(vae, "", { { "decoder.conv_in.weight", { 512, 16, 3, 3 } }, { "encoder.conv_in.weight", { 4, 3, 3, 3 } } }));
    t.assert_true("its network is an upscaler", mtmd_file_kind_of(net) == MTMD_FILE_UPSCALER && mtmd_models_upscale(vae + "," + net));
    const auto parts = mtmd_parts_open(vae + "," + net);
    auto key = [&](const char * name) { return gguf_find_key(parts.gguf.get(), name); };
    t.assert_equal("kind", std::string("kandinsky_sr"), std::string(gguf_get_val_str(parts.gguf.get(), key("clip.gen.image.projector_type"))));
    t.assert_equal("heads", 2u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.attention.head_count")));
    t.assert_equal("layers", 1u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.block_count")));
    t.assert_equal("noise levels", (size_t) 2, gguf_get_arr_n(parts.gguf.get(), key("clip.gen.image.sampling.sigmas")));
    auto type = [&](const char * name) { const ggml_tensor * x = ggml_get_tensor(parts.meta.get(), name); return x ? x->type : GGML_TYPE_COUNT; };
    t.assert_true("tables are exact, matrices take half", type("v.gen.dit.blocks.0.visual_modulation_table") == GGML_TYPE_F32 && type("v.gen.dit.blocks.0.self_attention.to_query.weight") == GGML_TYPE_F16);
    t.assert_true("its latent has no shift", parts.converted.at(parts.offsets.at("v.gen.vae.latent_mean")).values == std::vector<float>(16, 0.0f));
    tensors.pop_back();
    t.assert_true("a file without the tables is refused", write(net, about, tensors) && parts_refused(net + "," + vae));
    for (const auto & path : { net, vae }) { std::remove(path.c_str()); }
}

// the files of a model as they are published: names of the two networks, and a small Wan model written here
// LoRAs of rank 2 for the matrices of outs x ins values: file, names with a trailing dot, sizes, alpha (0: none), up and down all of one value each
// TRELLIS.2: eight files, the parts told apart by their tensors. The kernels of the dense decoder are turned so that one matrix reads the 27 neighbours, each with all of its values
static void test_separate_files_object(testing & t) {
    std::vector<std::string> files;
    auto one = [&](const std::string & name, const std::vector<std::pair<std::string, std::vector<int64_t>>> & tensors) {
        std::string header = "{";
        std::vector<float> data;
        for (const auto & [key, shape] : tensors) {
            size_t n = 1;
            std::string dims;
            for (int64_t d : shape) { n *= d; dims += (dims.empty() ? "" : ",") + std::to_string(d); }
            header += (header.size() > 1 ? ",\"" : "\"") + key + "\":{\"dtype\":\"F32\",\"shape\":[" + dims + "],\"data_offsets\":[" + std::to_string(4 * data.size()) + "," + std::to_string(4 * (data.size() + n)) + "]}";
            for (size_t i = 0; i < n; i++) { data.push_back((float) i); }
        }
        files.push_back("test-mtmd-parts-object-" + name + ".safetensors");
        t.assert_true("small file " + name, write_safetensors(files.back(), header + "}", data));
    };
    auto net = [&](const std::string & name, int64_t n_in) { one(name, { { "blocks.0.self_attn.to_qkv.weight", { 384, 128 } }, { "blocks.0.modulation", { 768 } }, { "blocks.0.mlp.mlp.0.weight", { 8, 128 } }, { "input_layer.weight", { 128, n_in } } }); };
    one("eye", { { "embeddings.register_tokens", { 1, 4, 4 } }, { "layer.0.layer_scale1.lambda1", { 4 } }, { "embeddings.patch_embeddings.weight", { 2, 3, 2, 2 } }, { "norm.weight", { 4 } } });
    {   // HY-Motion: its network, CLIP L, and the figure that lies beside them as plain numbers
        const size_t n_before = files.size();
        one("told", { { "motion_transformer.double_blocks.0.motion_qkv.weight", { 384, 128 } }, { "motion_transformer.double_blocks.0.motion_mlp.fc1.weight", { 512, 128 } }, { "null_ctxt_input", { 1, 1, 8 } }, { "mean", { 3 } }, { "special_game_vtxt_feat", { 1, 1, 4 } } });
        one("told-clip", { { "text_model.embeddings.token_embedding.weight", { 2, 768 } }, { "text_model.final_layer_norm.weight", { 768 } }, { "logit_scale", { 1 } } });
        const std::string told = files[n_before] + "," + files[n_before + 1];
        t.assert_true("HY-Motion makes what a sentence says", mtmd_models_told(told) && mtmd_models_object(told) && mtmd_models_make(told) == MTMD_MAKES_PICTURES && !mtmd_models_told(files[n_before + 1]));
        t.assert_true("without its figure it is refused", parts_refused(told));
        const std::filesystem::path wood = "dump_wooden";
        std::filesystem::create_directories(wood);
        const auto raw = [&](const char * name, const auto & values) { std::ofstream(wood / name, std::ios::binary).write((const char *) values.data(), values.size() * sizeof(values[0])); };
        raw("v_template.bin", std::vector<float> { 1.5f, 2.0f, 3.0f }); raw("j_template.bin", std::vector<float> { 0.0f, 1.0f, 0.0f }); raw("skinWeights.bin", std::vector<float> { 1.0f, 0.0f, 0.0f, 0.0f });
        raw("faces.bin", std::vector<uint16_t> { 0, 65535, 1 }); raw("skinIndice.bin", std::vector<uint16_t> { 0, 0, 0, 0 }); raw("kintree.bin", std::vector<int32_t> { -1 });
        {
            const mtmd_parts parts = mtmd_parts_open(told);
            auto has = [&](const char * name) { return ggml_get_tensor(parts.meta.get(), name) != nullptr; };
            t.assert_true("its parts have their names", has("v.gen.told.double_blocks.0.motion_qkv.weight") && has("v.gen.told.null_ctxt_input") && has("v.gen.text.0.final_layer_norm.weight"));
            t.assert_true("what no graph reads stays out of it", !has("v.gen.told.special_game_vtxt_feat") && !has("v.gen.text.0.logit_scale"));
            t.assert_true("numbers of each kind are read", values_of(parts, "v.gen.told.figure.v_template") == std::vector<float> { 1.5f, 2.0f, 3.0f } && values_of(parts, "v.gen.told.figure.faces") == std::vector<float> { 0.0f, 65535.0f, 1.0f } &&
                values_of(parts, "v.gen.told.figure.kintree") == std::vector<float> { -1.0f });
        }
        std::filesystem::remove_all(wood);
        for (size_t i = n_before; i < files.size(); i++) { std::filesystem::remove(files[i]); }
        files.resize(n_before);
    }
    {   // AnimateAnyMesh: two files, the text encoder lies in one of them, and what reads a motion stays out
        const size_t n_before = files.size();
        one("aam-mesh", { { "neighbor_layers.0.fn.to_q.weight", { 4, 4 } }, { "decoder_final_ca.fn.to_q.weight", { 4, 4 } }, { "point_embed.basis", { 3, 24 } }, { "enc_blocks.0.0.attn.to_v1.weight", { 4, 4 } }, { "enc_blocks.0.0.attn.to_v2.weight", { 4, 4 } },
            { "enc_blocks.0.1.ffn.ffn2.0.weight", { 4, 4 } }, { "dec_blocks.0.1.ffn.ffn2.0.weight", { 4, 4 } } });
        one("aam-flow", { { "backbone.resblocks.0.adaln_text.linear.weight", { 24, 4 } }, { "backbone.resblocks.0.mlp.c_fc.weight", { 16, 4 } }, { "clip_token_mlp.weight", { 4, 8 } }, { "clip_text_model.text_model.final_layer_norm.weight", { 8 } } });
        const std::string aam = files[n_before] + "," + files[n_before + 1];
        t.assert_true("AnimateAnyMesh is two files and takes an object", mtmd_models_object(aam) && mtmd_models_bones(aam) && !mtmd_models_told(aam) && parts_refused(files[n_before]) && parts_refused(files[n_before + 1]));
        {
            const mtmd_parts parts = mtmd_parts_open(aam);
            auto has = [&](const char * name) { return ggml_get_tensor(parts.meta.get(), name) != nullptr; };
            t.assert_true("its parts have their names", has("v.gen.aam_mesh.enc_blocks.0.0.attn.to_v1.weight") && has("v.gen.aam_flow.clip_token_mlp.weight") && has("v.gen.text.0.final_layer_norm.weight") && has("v.gen.aam_mesh.dec_blocks.0.1.ffn.ffn2.0.weight"));
            t.assert_true("what reads a motion stays out", !has("v.gen.aam_mesh.enc_blocks.0.0.attn.to_v2.weight") && !has("v.gen.aam_mesh.enc_blocks.0.1.ffn.ffn2.0.weight"));
        }
        for (size_t i = n_before; i < files.size(); i++) { std::filesystem::remove(files[i]); }
        files.resize(n_before);
    }
    {   // UniRig: two files, a kernel over space becomes a matrix
        const size_t n_before = files.size();
        one("rig-bones", { { "model.transformer.model.decoder.embed_positions.weight", { 6, 128 } }, { "model.transformer.model.decoder.embed_tokens.weight", { 4, 128 } }, { "model.mesh_encoder.encoder.input_proj.weight", { 8, 54 } } });
        one("rig-skin", { { "model.voxel_skin_embed.weight", { 16, 1 } }, { "model.skinweight_pred.net.0.weight", { 8, 16 } }, { "model.mesh_encoder.embedding.stem.conv.weight", { 2, 5, 5, 5, 9 } } });
        const std::string rig = files[n_before] + "," + files[n_before + 1];
        t.assert_true("UniRig is two files", mtmd_models_object(rig) && mtmd_models_bones(rig) && parts_refused(files[n_before]) && parts_refused(files[n_before + 1]));
        {
            const mtmd_parts parts = mtmd_parts_open(rig);
            const ggml_tensor * k = ggml_get_tensor(parts.meta.get(), "v.gen.rig_skin.mesh_encoder.embedding.stem.conv.weight");
            t.assert_true("its kernel is a matrix", k && k->ne[0] == 125 * 9 && k->ne[1] == 2 && ggml_get_tensor(parts.meta.get(), "v.gen.rig_bones.mesh_encoder.encoder.input_proj.weight"));
        }
        for (size_t i = n_before; i < files.size(); i++) { std::filesystem::remove(files[i]); }
        files.resize(n_before);
    }
    net("ss-flow", 8); net("shape-512", 32); net("shape-1024", 32); net("tex-512", 64); net("tex-1024", 64);
    one("ss-dec", { { "middle_block.0.conv1.weight", { 2, 3, 3, 3, 3 } }, { "input_layer.weight", { 2, 8, 3, 3, 3 } }, { "out_layer.2.weight", { 1, 2, 3, 3, 3 } } });
    one("shape-dec", { { "from_latent.weight", { 4, 32 } }, { "blocks.0.0.conv.weight", { 2, 3, 3, 3, 2 } }, { "output_layer.weight", { 7, 4 } } });
    one("tex-dec", { { "from_latent.weight", { 4, 32 } }, { "blocks.0.0.conv.weight", { 2, 3, 3, 3, 2 } }, { "output_layer.weight", { 6, 4 } } });
    std::string list, short_list;
    for (const auto & f : files) {
        list += (list.empty() ? "" : ",") + f;
        if (f.find("shape-dec") == std::string::npos) { short_list += (short_list.empty() ? "" : ",") + f; }
    }
    t.assert_true("a missing part is told", parts_refused(short_list));
    t.assert_true("it makes objects", mtmd_models_object(list) && !mtmd_models_upscale(list) && mtmd_models_make(list) == MTMD_MAKES_PICTURES);
    const mtmd_parts parts = mtmd_parts_open(list);
    auto has = [&](const std::string & name) { return ggml_get_tensor(parts.meta.get(), name.c_str()) != nullptr; };
    t.assert_true("each part has its name", has("v.gen.flow_places.input_layer.weight") && has("v.gen.flow_shape_low.input_layer.weight") && has("v.gen.flow_shape.input_layer.weight") && has("v.gen.flow_looks.input_layer.weight"));
    t.assert_true("what no graph reads stays out", !has("v.gen.eye.norm.weight") && !has("v.gen.flow_looks_low.input_layer.weight"));
    const ggml_tensor * w = ggml_get_tensor(parts.meta.get(), "v.gen.voxels_structure.middle_block.0.conv1.weight");
    t.assert_true("a kernel is a matrix", w && w->ne[0] == 81 && w->ne[1] == 2 && w->type == GGML_TYPE_F16);
    const auto v = values_of(parts, "v.gen.voxels_structure.middle_block.0.conv1.weight");
    bool right = v.size() == 162;
    for (int out = 0; right && out < 2; out++) { for (int k = 0; k < 27; k++) { for (int in = 0; in < 3; in++) { right = right && v[(out * 27 + k) * 3 + in] == (float) ((out * 3 + in) * 27 + k); } } }
    t.assert_true("its values lie neighbour by neighbour", right);
    t.assert_true("no background remover", !has("v.gen.cutter.bb.model.patch_embed.proj.weight"));
    const std::string bent = "decoder.decoder_block1.dec_att.aspp_deforms.1.atrous_conv.regular_conv.weight";
    one("cut_1", { { "bb.patch_embed.proj.weight", { 2, 3, 4, 4 } }, { "squeeze_module.0.conv_in.weight", { 2, 3, 3, 3 } }, { bent, { 2, 3, 3, 3 } }, { "decoder.gdt_convs_pred_4.0.weight", { 1, 16, 1, 1 } } });
    {
        const mtmd_parts more = mtmd_parts_open(list + "," + files.back());
        auto of = [&](const std::string & name) { return ggml_get_tensor(more.meta.get(), mtmd_tensor_name("v.gen.cutter_1." + name).c_str()); };
        const ggml_tensor * k = of("squeeze_module.0.conv_in.weight"), * b = of(bent);
        t.assert_true("its kernels stay kernels", k && k->ne[0] == 3 && k->ne[1] == 3 && k->ne[2] == 3 && k->ne[3] == 2 && k->type == GGML_TYPE_F16);
        t.assert_true("a kernel that is bent at each pixel is a matrix", b && b->ne[0] == 27 && b->ne[1] == 2);
        t.assert_true("what only its training reads stays out", !of("decoder.gdt_convs_pred_4.0.weight"));
        const auto y = values_of(more, mtmd_tensor_name("v.gen.cutter_1." + bent));
        bool lies = y.size() == 54;
        for (int out = 0; lies && out < 2; out++) { for (int p = 0; p < 9; p++) { for (int in = 0; in < 3; in++) { lies = lies && y[(out * 9 + p) * 3 + in] == (float) ((out * 3 + in) * 9 + p); } } }
        t.assert_true("point by point", lies);
    }
    {   // windows: each cell goes into one window and comes back from there, moved or not; two cells see each other only where they are neighbours in the picture
        const auto in = mtmd_graph_birefnet_1::inputs_of(std::vector<float>(3 * 1024 * 1024));
        bool back = true, seen = true;
        for (int side : { 256, 128, 64, 32, 16 }) {
            for (const char * way : { "_", "_moved_" }) {
                const auto & reads = in.places.at("inp_reads" + (way + std::to_string(side))), & places = in.places.at("inp_back" + (way + std::to_string(side)));
                back = back && places.size() == (size_t) side * side;
                for (int i = 0; back && i < side * side; i++) { back = reads[places[i]] == i; }
            }
            const auto & reads = in.places.at("inp_reads_moved_" + std::to_string(side));
            const auto & mask = in.values.at("inp_mask_" + std::to_string(side));
            for (size_t i = 0; seen && i < mask.size(); i++) {
                const int q = reads[i / 144], k = reads[i / (144 * 144) * 144 + i % 144];
                if (q == side * side || k == side * side) { continue; }
                seen = (mask[i] == 0.0f) == (std::abs(q / side - k / side) < 12 && std::abs(q % side - k % side) < 12);
            }
        }
        t.assert_true("cells come back from their windows", back);
        t.assert_true("cells of both ends of the picture do not see each other", seen);
    }
    one("cut", { { "bb.model.patch_embed.proj.weight", { 2, 3, 4, 4 } }, { "squeeze_module.0.conv_in.weight", { 2, 3, 3, 3 } }, { "decoder.pyramid_necks.0.conv.weight", { 2, 3, 1, 1 } }, { "decoder.or_module.stages.0.gdt_convs_pred.0.weight", { 1, 16, 1, 1 } } });
    {
        const mtmd_parts more = mtmd_parts_open(list + "," + files.back());
        auto of = [&](const std::string & name) { return ggml_get_tensor(more.meta.get(), mtmd_tensor_name("v.gen.cutter." + name).c_str()); };
        const ggml_tensor * k = of("squeeze_module.0.conv_in.weight"), * m = of("decoder.pyramid_necks.0.conv.weight"), * p = of("bb.model.patch_embed.proj.weight");
        t.assert_true("its kernels stay kernels", k && k->ne[0] == 3 && k->ne[1] == 3 && k->ne[2] == 3 && k->ne[3] == 2 && k->type == GGML_TYPE_F16);
        t.assert_true("one that reads a single cell is a matrix, and that of the patches too", m && m->ne[0] == 3 && m->ne[1] == 2 && p && p->ne[0] == 48 && p->ne[1] == 2);
        t.assert_true("what only its training reads stays out", !of("decoder.or_module.stages.0.gdt_convs_pred.0.weight"));
    }
    {   // the picture as each level reads it: with a border, mirrored at the edge. And cells come back from their windows
        static constexpr int n = mtmd_graph_birefnet::n_side;
        std::vector<float> image((size_t) 3 * n * n);
        for (size_t i = 0; i < image.size(); i++) { image[i] = (float) i; }
        const auto x = mtmd_graph_birefnet::patches_of(image, 128); // 8 pixels and 1 more on each side
        t.assert_equal("values of a cell", (size_t) 300 * 128 * 128, x.size());
        t.assert_true("mirrored corner", x[0] == (float) (n + 1) && x[11] == 0.0f && x[1] == (float) n);
        const size_t cell = 300 * (2 * 128 + 5);
        t.assert_true("inside", x[cell + 11] == (float) (16 * n + 40) && x[cell] == (float) (15 * n + 39) && x[cell + 211] == (float) (2 * n * n + 16 * n + 40));
        const auto in = mtmd_graph_birefnet::inputs_of(image);
        bool back = true, together = true;
        for (int side : { 32, 64, 128, 256 }) {
            const auto & reads = in.places.at("inp_reads_" + std::to_string(side)), & places = in.places.at("inp_back_" + std::to_string(side));
            for (int i = 0; i < side * side; i++) {
                back = back && reads[places[i]] == i;
                const int first = reads[i / 256 * 256];
                together = together && reads[i] / side / 16 == first / side / 16 && reads[i] % side / 16 == first % side / 16;
            }
        }
        t.assert_true("cells come back from their windows", back);
        t.assert_true("a window holds 16 x 16 cells side by side", together);
    }
    for (const auto & f : files) { std::remove(f.c_str()); }

    const auto levels = mtmd_graph_trellis::levels(4, 3.0f);
    t.assert_true("noise levels", levels.size() == 5 && levels[0] == 1.0f && std::fabs(levels[2] - 0.75f) < 1e-6f && levels[4] == 0.0f);
    const std::vector<float> x = { 1.0f, -1.0f, 2.0f, 0.5f }, with = { 0.5f, 0.25f, -1.0f, 1.0f }, without = { 0.0f, 0.5f, -0.5f, 0.0f };
    t.assert_true("guidance of 1 is the picture alone", max_diff(mtmd_graph_trellis::guided(x, 0.8f, with, without, 1.0f, 0.5f), with, 4) < 1e-6f);
    const auto v5 = mtmd_graph_trellis::guided(x, 0.8f, with, without, 5.0f, 1.0f); // the result has the spread of that with the picture alone
    auto spread = [&](const std::vector<float> & v) {
        double sum = 0.0, squares = 0.0;
        for (int i = 0; i < 4; i++) { const double y = x[i] - 0.8 * v[i]; sum += y; squares += y * y; }
        return std::sqrt(squares / 4 - sum / 4 * sum / 4);
    };
    t.assert_true("rescaled guidance", std::fabs(spread(v5) - spread(with)) < 1e-5);
}

static void test_idol(testing & t) {
    // the points of a cell are shared by its eight parts as the scores say, and none is lost wherever the first mark stands
    const float scores[8] = { std::log(4.0f), std::log(2.0f), std::log(1.0f), -100.0f, -100.0f, std::log(1.0f), -100.0f, -100.0f };
    t.assert_true("shares", mtmd_graph_idol::shares(scores, 8, 0.5f) == std::vector<int>({ 4, 2, 1, 0, 0, 1, 0, 0 }));
    bool all = true, close = true;
    for (int n : { 1, 3, 100, 8192 }) {
        for (float at : { 0.0f, 0.3f, 0.99999994f }) {
            const auto part = mtmd_graph_idol::shares(scores, n, at);
            all = all && std::accumulate(part.begin(), part.end(), 0) == n;
            close = close && std::abs(part[0] - n / 2) <= 1;
        }
    }
    t.assert_true("no point is lost", all);
    t.assert_true("never more than one off", close);

    // waves of a place: sines of a direction, then its cosines, then the next direction, zeros behind them
    const auto w = mtmd_graph_idol::point_waves({ 0.5f, 0.0f, 1.0f });
    t.assert_true("waves", w.size() == 1024 && std::fabs(w[0] - 1.0f) < 1e-6f && std::fabs(w[170]) < 1e-6f && w[340] == 0.0f && w[510] == 1.0f && std::fabs(w[850] + 1.0f) < 1e-6f && w[1020] == 0.0f && w[1023] == 0.0f);
    const auto r = mtmd_graph_idol::row_waves({ 0.25f, 0.0f, 0.0f });
    t.assert_true("waves of a row", r.size() == 1024 && std::fabs(r[0] - 1.0f) < 1e-6f && std::fabs(r[1]) < 1e-6f && std::fabs(r[171] + 1.0f) < 1e-6f && std::fabs(r[16] - r[0]) < 1e-6f);

    // zeros from the network: small, faint, not turned Gaussians at their point, which stand upright in the file
    std::vector<float> made(480, 0.0f);
    made[3 * 5 + 2] = 100.0f; // the sixth: as far along the last axis as it can go
    const auto s = mtmd_graph_idol::splats_of({ 0.5f, 0.5f, 0.75f }, made);
    t.assert_equal("Gaussians of a point", (size_t) 32, s.n);
    t.assert_true("its place, up is y", s.places[0] == 0.0f && std::fabs(s.places[1] - 0.25f) < 1e-6f && s.places[2] == 0.0f);
    t.assert_true("moved by what the network says", std::fabs(s.places[3 * 5 + 1] - 0.25f - 0.75f * std::log(2.0f)) < 1e-5f && s.places[3 * 5] == 0.0f);
    t.assert_true("size", std::fabs(std::exp(s.sizes[0]) - std::sqrt(0.004 * 0.004 + 0.0009 * 0.0009)) < 1e-6);
    t.assert_true("how solid", std::fabs(1.0f / (1.0f + std::exp(-s.opacity[0])) - 0.1f) < 1e-6f);
    t.assert_true("turned with the axes", s.turns[0] == 0.5f && s.turns[1] == -0.5f && s.turns[2] == -0.5f && s.turns[3] == -0.5f);
    // a turned Gaussian keeps its axes: its own first axis, turned and then moved to the file's axes, is what the file's turn makes of it
    made[32 * 9] = 2.0f; made[32 * 9 + 1] = 3.0f; made[32 * 9 + 2] = -4.0f; made[32 * 9 + 3] = 5.0f; // = 1.2, 0.3, -0.4, 0.5 before it is normed
    const auto first = [](float w, float x, float y, float z) { const float n = w*w + x*x + y*y + z*z; return std::vector<float> { (w*w + x*x - y*y - z*z) / n, 2 * (x*y + w*z) / n, 2 * (x*z - w*y) / n }; };
    const auto here = first(1.2f, 0.3f, -0.4f, 0.5f), q = mtmd_graph_idol::splats_of({ 0.5f, 0.5f, 0.75f }, made).turns, there = first(q[0], q[1], q[2], q[3]);
    t.assert_true("a turned one too", std::fabs(there[0] - here[1]) < 1e-5f && std::fabs(there[1] - here[2]) < 1e-5f && std::fabs(there[2] - here[0]) < 1e-5f);
}

static void test_direct3d(testing & t) {
    static constexpr float radius = 0.31f;
    auto away = [](const std::array<float, 3> & p) { return std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) - radius; };
    // a mesh of a ball: how far it is from it, how many edges have a triangle on one side alone, and its volume
    auto check = [&](const std::string & name, const voxel_mesh & m, float most) {
        float worst = 0.0f;
        for (const auto & p : m.vertices) { worst = std::max(worst, std::fabs(away(p))); }
        t.assert_true(name + ": near the ball", !m.faces.empty() && worst < most);
        std::map<std::pair<uint32_t, uint32_t>, int> edges;
        double volume = 0.0;
        for (const auto & f : m.faces) {
            for (int i = 0; i < 3; i++) { edges[{ f[i], f[(i + 1) % 3] }]++; }
            const auto & a = m.vertices[f[0]], & b = m.vertices[f[1]], & c = m.vertices[f[2]];
            volume += a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
        }
        t.assert_true(name + ": closed", std::all_of(edges.begin(), edges.end(), [&](const auto & e) { return edges.count({ e.first.second, e.first.first }) > 0; }));
        t.assert_true(name + ": looks away from what it encloses", std::fabs(volume / 6.0 / (4.0 / 3.0 * 3.14159265 * radius * radius * radius) - 1.0) < 0.01);
    };
    for (float sign : { 1.0f, -1.0f }) {
        voxel_mesh ball;
        size_t n_asked = 0;
        t.assert_true("the field answers", surface_of_field([&](const std::vector<std::array<float, 3>> & points, std::vector<float> & values) {
            n_asked += points.size();
            for (const auto & p : points) { values.push_back(sign * std::tanh(20.0f * away(p))); }
            return true;
        }, 16, 3, 1.01f, 0.95f, ball));
        check("a field", ball, 0.001f);
        t.assert_true("most of a field is not asked", n_asked < 121 * 121 * 121 / 3);

        static constexpr int n_grid = 128, n_block = 8;
        const auto blocks = mesh_blocks(ball, n_grid, n_block);
        std::vector<float> values;
        for (const auto & b : blocks) {
            for (int i = 0; i < 512; i++) { values.push_back(sign * away({ (b[0] * 8 + i / 64) / 127.0f - 0.5f, (b[1] * 8 + i / 8 % 8) / 127.0f - 0.5f, (b[2] * 8 + i % 8) / 127.0f - 0.5f })); }
        }
        auto again = surface_of_blocks(blocks, values, n_grid, n_block, 0.0f);
        check("blocks", again, 0.0005f);
        voxel_mesh cube = ball;
        mesh_fit(cube, 0.99999f);
        for (auto & v : cube.vertices) { for (float & x : v) { x += 0.5f; } }
        const auto at = mesh_voxels(cube, 64);
        std::vector<float> places;
        for (const auto & v : at) { for (int c = 0; c < 3; c++) { places.push_back(v[c] + 0.5f); } }
        const voxel_index index(at);
        float off = 0.0f;
        for (const auto & v : cube.vertices) { // the "colour" of each voxel is its place, so what a corner gets must be about its own
            t.assert_true("each corner lies in a voxel", index.find({ (int) (v[0] * 64), (int) (v[1] * 64), (int) (v[2] * 64) }) >= 0);
            float got[3];
            voxel_look(index, places, 3, { v[0] * 64, v[1] * 64, v[2] * 64 }, got);
            for (int c = 0; c < 3; c++) { off = std::max(off, std::fabs(got[c] - v[c] * 64)); }
        }
        t.assert_true("colours of the corners", off < 0.75f && std::is_sorted(at.begin(), at.end()) && at.size() < 64 * 64 * 8);
        mesh_fit(again, 1.9f);
        float most = 0.0f;
        for (const auto & v : again.vertices) { most = std::max(most, std::fabs(v[1])); }
        t.assert_true("the longest side is as asked", std::fabs(most - 0.95f) < 0.001f);
    }
    const std::array<float, 3> flat[3] = { { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f } };
    t.assert_true("a triangle in a box", triangle_in_box(flat, { 0.5f, 0.5f, 0.0f }, 0.1f) && triangle_in_box(flat, { 0.2f, 0.2f, 0.09f }, 0.1f));
    t.assert_true("a triangle beside a box", !triangle_in_box(flat, { 0.7f, 0.7f, 0.0f }, 0.1f) && !triangle_in_box(flat, { 0.2f, 0.2f, 0.2f }, 0.1f));

    { // each head has its q, k and v behind each other
        ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        const ggml_tensor * k = mtmd_graph_vecshape::head_first(ctx, { ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 24, 2) }, 2, 1, 3)->src[0]; // 2 heads of 4
        t.assert_true("parts of the heads", k->ne[0] == 4 && k->ne[1] == 2 && k->ne[2] == 2 && k->view_offs == 4 * sizeof(float) && k->nb[1] == 12 * sizeof(float) && k->nb[2] == 24 * sizeof(float));
        ggml_free(ctx);
    }
    // windows of blocks: each block stands in one, with those beside it, and comes back from where it was put
    for (int moved : { 0, 2 }) {
        std::vector<std::array<int32_t, 3>> blocks;
        for (int i = 0; i < 512; i++) { if (i % 3 != 1) { blocks.push_back({ i / 64, i / 8 % 8, i % 8 }); } }
        const auto s = mtmd_graph_direct3d::windows_of(blocks, 4, moved);
        bool back = s.order.size() == blocks.size() && s.back.size() == blocks.size(), together = true;
        for (size_t i = 0; back && i < blocks.size(); i++) { back = s.order[s.back[i]] == (int32_t) i; }
        size_t from = 0;
        for (int n : s.sizes) {
            for (int i = 1; i < n; i++) { for (int c = 0; c < 3; c++) { together = together && (blocks[s.order[from + i]][c] + moved) / 4 == (blocks[s.order[from]][c] + moved) / 4; } }
            from += n;
        }
        t.assert_true("blocks in windows", back && together && from == blocks.size() && s.sizes.size() == (moved ? 27 : 8));
    }
    const auto d = mtmd_graph_direct3d::time_waves(0.5f);
    t.assert_true("waves of its time", d.size() == 1536 && std::fabs(d[0] - std::sin(500.0f)) < 1e-6f && std::fabs(d[768] - std::cos(500.0f)) < 1e-6f);
    { // Kandinsky3D: the places of its coarse rows, and what a corner knows of the way to a voxel
        using kan = mtmd_graph_kandinsky3d;
        static_assert(kan::rows_seen(64) == 2048 && kan::rows_seen(128) == 8192, "half a window of the decoder that the publisher trained, 4096 and 16384");
        t.assert_true("its eye ends before the norm that it learned, that of Direct3D does not", mtmd_eye_without_norm("eye_large", true) && mtmd_eye_without_norm("eye", false) && !mtmd_eye_without_norm("eye_large", false));
        const auto at = kan::lattice();
        t.assert_true("a lattice with two voxels a cell", at.size() == 7471 && at[0] == voxel{ -14, -14, -14 } && at[1] == voxel{ -14, -14, -12 } && at[3375] == voxel{ -15, -15, -15 } && at.back() == voxel{ 15, 15, 15 });
        const auto ways = kan::offset_table();
        t.assert_equal("ways from a corner", size_t(56 * kan::n_offset_values), ways.size());
        t.assert_true("the nearest one", std::fabs(std::fabs(ways[0]) - 0.57735f) < 1e-4f && std::fabs(ways[33] - 1.0f) < 1e-4f && std::fabs(ways[34] - 1.0f) < 1e-4f && ways[35] == 0.0f && std::fabs(ways[6] - std::cos(ways[0] * 2)) < 1e-6f);
        float most = 0.0f;
        for (size_t i = 0; i < ways.size(); i += kan::n_offset_values) { most = std::max(most, ways[i]); }
        t.assert_true("the longest way along an axis, short enough not to be eased", std::fabs(most - std::sqrt(3.0f)) < 1e-5f);
        const std::array<float, 3> p = { 0.25f, 0.0f, 0.0f };
        const auto waves = kan::place_waves({ p }, 9, 512.0f);
        t.assert_true("sines of an axis, then its cosines", waves.size() == kan::n_place_values && std::fabs(waves[4] - std::sin(0.5f)) < 1e-6f && std::fabs(waves[13] - std::cos(0.5f)) < 1e-6f && waves[30] == 1.0f);
        t.assert_true("waves of the time", std::fabs(kan::time_waves(0.0f)[0] - 1.41421f) < 1e-4f && std::fabs(kan::time_waves(1.0f)[1] - (float) (std::sqrt(2.0) * std::cos(10000.0 * std::pow(10000.0, -1.0 / 256)))) < 1e-3f);
    }
    { // its colours: the steps, where the rows stand and how large the picture is shown
        using kan = mtmd_graph_kandinsky3d_colours;
        const auto levels = kan::levels(20);
        t.assert_true("steps", levels.size() == 21 && levels[0] == 1.0f && kan::time_of(1, 20) == 947.0f && kan::time_of(19, 20) == 1.0f && kan::time_of(0, 1) == 1000.0f && levels[20] == 0.0f);
        t.assert_true("shifted", std::fabs(levels[1] - 0.985940f) < 1e-5f && std::fabs(levels[19] - 0.0039128f) < 1e-6f);
        std::vector<int32_t> rows, columns;
        kan::places(rows, columns);
        t.assert_equal("rows", size_t(16 + 1024 + 6144), rows.size());
        t.assert_true("places", rows[15] == 0 && columns[15] == 0 && columns[17] == 4 && rows[16 + 64] == 2 && columns[16 + 64] == 0 && rows[16 + 1023] == 30 && rows[16 + 1024] == 64 && columns[16 + 1024] == 0 && rows.back() == 254 && columns.back() == 252);
        std::vector<unsigned char> thing(4 * 20 * 30, 0); // 10 wide and 20 high, red
        for (int y = 5; y < 25; y++) { for (int x = 5; x < 15; x++) { thing[4 * (y * 20 + x)] = thing[4 * (y * 20 + x) + 3] = 255; } }
        const auto shown = object_cut_like(thing.data(), 20, 30, { { 60, 60 }, { 21, 41 } }, 64); // as the second box, a tenth larger: 22 x 44
        auto red = [&](int x, int y) { return shown[4 * (y * 64 + x)] > 0.9f && shown[4 * (y * 64 + x) + 3] > 0.9f; };
        auto bare = [&](int x, int y) { return shown[4 * (y * 64 + x) + 3] == 0.0f; };
        t.assert_true("as large as in its view", red(22, 11) && red(41, 52) && bare(20, 30) && bare(43, 30) && bare(30, 9) && bare(30, 54));
        t.assert_true("nothing to show", object_cut_like(std::vector<unsigned char>(16, 0).data(), 2, 2, { { 1, 1 } }, 64).empty());
    }
    { // the colours of Hunyuan3D: its steps as diffusers takes them, the learned places as torch makes them fewer, and which voxels a cell shows
        using hy = mtmd_graph_hunyuan3d_colours;
        const auto noises = hy::noises(15);
        t.assert_true("noise", noises.size() == 16 && std::fabs(noises[0] - 4096.0) < 0.01 && std::fabs(noises[1] - 29.0427) < 0.01 && std::fabs(noises[14] - 0.275203) < 1e-5 && noises[15] == 0.0);
        t.assert_true("times", hy::time_of(0, 15) == 999.0f && hy::time_of(1, 15) == 932.0f && hy::time_of(2, 15) == 866.0f && hy::time_of(14, 15) == 66.0f);
        hy::steps way = { noises };
        std::vector<float> x = { 1.0f, -0.5f };
        const std::map<int, std::array<float, 2>> known = { { 0, { 0.995999f, -0.470957f } }, { 1, { 0.990775f, -0.435959f } }, { 2, { 0.984103f, -0.395128f } }, { 8, { 0.904557f, -0.140516f } }, { 14, { 0.726092f, -0.018511f } } };
        for (int i = 0; i < 15; i++) {
            way.go(i, { 0.3f * x[0] - 0.2f + 0.01f * i, std::sin(2.0f * x[1]) }, x);
            if (const auto it = known.find(i); it != known.end()) { t.assert_true("step " + std::to_string(i), std::fabs(x[0] - it->second[0]) < 2e-5f && std::fabs(x[1] - it->second[1]) < 2e-5f); }
        }
        std::vector<float> table((1 + 37 * 37) * hy::n_eye_width, 7.0f);
        for (int i = 0; i < 37 * 37; i++) { table[(1 + i) * (size_t) hy::n_eye_width + 5] = std::sin(i * 0.37f) + i / 500.0f; }
        const auto fewer = hy::eye_places(table, 16);
        auto at = [&](int row, int column) { return fewer[(1 + row * 16 + column) * (size_t) hy::n_eye_width + 5]; };
        t.assert_true("places of the patches", fewer.size() == (size_t) hy::n_seen * hy::n_eye_width && fewer[5] == 7.0f && std::fabs(fewer[hy::n_eye_width] - 7.0f) < 1e-4f &&
            std::fabs(at(0, 0) - 0.80257f) < 1e-3f && std::fabs(at(0, 15) - 1.02225f) < 1e-3f && std::fabs(at(7, 9) - 2.29042f) < 1e-3f && std::fabs(at(15, 15) - 3.1944f) < 1e-3f);
        std::vector<float> places(3 * (size_t) hy::n_views * hy::n_view * hy::n_view, 1.0f);
        for (int y = 8; y < 16; y++) { for (int c = 0; c < 16; c++) { const float p[3] = { 0.25f, 0.5f, 0.75f }; std::copy_n(p, 3, &places[3 * (((size_t) 2 * hy::n_view + y) * hy::n_view + c)]); } } // in the third view, two cells beside each other in the second row
        const auto voxels = hy::voxels_of(places, 2);
        t.assert_equal("cells of all levels", (size_t) hy::n_places, voxels.size());
        t.assert_true("voxels", voxels[2 * 4096 + 64] == 383 && voxels[2 * 4096 + 65] == 383 && voxels[2 * 4096] == 0 && voxels[2 * 4096 + 66] == 0 && voxels[6 * 4096 + 2 * 1024] == 191 && voxels[6 * 5120 + 2 * 256] == 95 && voxels[6 * 5376 + 2 * 64] == 0);
        float turn[3] = { 1.0f, 0.0f, 0.0f }, place[3]; // the front
        hy::shown_turn(turn);
        hy::shown(std::array<float, 3>{ 0.2f, 0.1f, 0.3f }.data(), place);
        t.assert_true("the front looks along minus y", turn[0] == 0.5f && turn[1] == 0.0f && turn[2] == 0.5f && place[0] > 0.5f && place[1] < 0.5f && std::fabs(place[2] - (0.5f + 0.3f * 1.2f / 1.15f)) < 1e-6f);
    }
    mtmd_parts::made one, two; // the experts of a layer are one tensor
    one.values = { 1.0f, 2.0f };
    two.values = { 3.0f, 4.0f };
    one.more = { two };
    const auto both = one.bytes();
    t.assert_true("tensors one behind the other", both.size() == one.size() && both.size() == 16 && ((const float *) both.data())[2] == 3.0f && ((const float *) both.data())[1] == 2.0f);
    const auto w = mtmd_graph_vecshape::time_waves(0.5f, 3072);
    t.assert_true("waves of the time", w.size() == 3072 && std::fabs(w[0] - std::sin(0.5f)) < 1e-6f && std::fabs(w[1536] - std::cos(0.5f)) < 1e-6f);
    const std::array<float, 3> point = { 0.1f, -0.2f, 0.3f };
    const auto p = mtmd_graph_vecshape::point_waves(&point, 1);
    t.assert_true("waves of a point", p.size() == 51 && p[1] == -0.2f && std::fabs(p[3 + 8 + 2] - std::sin(-0.8f)) < 1e-6f && std::fabs(p[27 + 16 + 7] - std::cos(38.4f)) < 1e-4f);
    const unsigned char dot[2 * 3 * 4] = { 0, 0, 0, 0, 255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 51 };
    const auto cut = object_cut_tight(dot, 2, 3, 0.5f, 1.0f); // a red point and below it a black one of a fifth, in a picture of 2 x 3
    t.assert_true("cut", cut.side == 2 && cut.rgb.size() == 12);
    t.assert_true("the points, one over grey", cut.rgb[0] == 1.0f && cut.rgb[1] == 0.0f && std::fabs(cut.rgb[6] - 0.4f) < 1e-6f);
    t.assert_true("beside them", cut.rgb[3] == 1.0f && cut.rgb[4] == 1.0f && cut.rgb[9] == 1.0f);
}

static void test_moge(testing & t) {
    using moge = mtmd_graph_moge;
    const auto a = moge::size_of(1024, 1024), b = moge::size_of(2048, 1024);
    t.assert_true("patches", a.w == 60 && a.h == 60 && b.w == 85 && b.h == 42);
    const auto p = moge::plane(4, 2, 2.0);
    t.assert_true("plane", p.size() == 16 && std::fabs(p[0] + 0.75f * 2 / std::sqrt(5.0f)) < 1e-6f && p[0] == p[4] && p[0] == -p[3] && std::fabs(p[8] + 0.5f / std::sqrt(5.0f)) < 1e-6f && p[8] == p[11] && p[8] == -p[12]);

    // a slope with a step: every level against a search over all voxels
    static constexpr int w = 48, h = 32;
    std::vector<float> logs(w * h);
    for (int i = 0; i < w * h; i++) { logs[i] = (i % w) / 200.0f + (i / w > 20 ? 0.5f : 0.0f) - 1.0f; }
    const auto v = moge::levels_of(logs, w, h);
    int32_t least = 1 << 30;
    for (float x : logs) { least = std::min(least, (int32_t) std::nearbyint(x * 256)); }
    std::vector<voxel> at;
    for (int i = 0; i < w * h; i++) { at.push_back({ i / w, i % w, (int32_t) std::nearbyint(logs[i] * 256) - least }); }
    bool same = true;
    for (int level = 0; level < moge::n_levels; level++) {
        const auto & l = v.levels[level];
        same = same && l.n == (int) at.size() && l.reads == voxel_neighbours(at);
        if (level + 1 == moge::n_levels) {
            for (size_t i = 0; i < at.size(); i++) { same = same && l.above[i] == at[i][0] * (w / 16) + at[i][1]; }
            break;
        }
        const int m = v.levels[level + 1].n;
        std::vector<voxel> next(m);
        std::vector<int> count(m, 0);
        for (size_t i = 0; i < at.size(); i++) { next[l.above[i]] = { at[i][0] / 2, at[i][1] / 2, at[i][2] / 2 }; count[l.above[i]]++; }
        for (size_t i = 0; i < at.size(); i++) { same = same && next[l.above[i]] == voxel { at[i][0] / 2, at[i][1] / 2, at[i][2] / 2 }; }
        for (int j = 0; j < m; j++) {
            int n = 0;
            for (int k = 0; k < 8; k++) { const int32_t i = l.below[(size_t) k * m + j]; if (i < l.n) { n++; same = same && l.above[i] == j; } }
            same = same && n == count[j] && std::fabs(l.part[j] * n - 1) < 1e-6f;
        }
        auto sorted = next;
        std::sort(sorted.begin(), sorted.end());
        same = same && std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
        at = next;
    }
    t.assert_true("voxels", same);
}

static void test_grog3d(testing & t) {
    using grog3d = mtmd_graph_grog3d;
    t.assert_true("patches", grog3d::patches_across(1024, 768) == 43 && grog3d::patches_across(512, 512) == 32 && grog3d::patches_across(1, 4000) == 1);
    const auto waves = grog3d::map_waves(4, 2, 2.0, 8);
    const double at = 2 / std::sqrt(5.0) * -0.75;
    t.assert_true("waves of a map", waves.size() == 64 && std::fabs(waves[0] - 0.1 * std::sin(at)) < 1e-6 && std::fabs(waves[8] - 0.1 * std::sin(at / 10)) < 1e-6 && std::fabs(waves[16] - 0.1 * std::cos(at)) < 1e-6 && waves[32] == waves[33] && waves[32] == -waves[36]);

    std::vector<float> cos, sin; // of a wide picture: each side by itself, or both by the longer one
    mtmd_graph_trellis::eye_places(4, 2, cos, sin, 3, true);
    t.assert_true("places by the longer side", cos.size() == 64 * 11 && cos[64 * 2] == 1.0f && std::fabs(sin[64 * 3] - std::sin(2 * 3.14159265 * -0.75)) < 1e-5 && std::fabs(sin[64 * 3 + 16] - std::sin(2 * 3.14159265 * -0.75)) < 1e-5);
    mtmd_graph_trellis::eye_places(4, 2, cos, sin, 3);
    t.assert_true("each by itself", std::fabs(sin[64 * 3] - std::sin(2 * 3.14159265 * -0.5)) < 1e-5 && std::fabs(sin[64 * 3 + 16] - std::sin(2 * 3.14159265 * -0.75)) < 1e-5);

    // two cameras look at the same wall, 2 ahead of the first one; the second stands 1 to the right and is turned by 90 degrees to the left around the axis down
    static constexpr int w = 8, h = 4;
    const float right_angle = 1.5707963f, half = 0.70710678f;
    const scene_camera first = { 0, 0, 0, 0, 0, 0, 1, 2 * std::atan(0.5f), right_angle }, second = { 0, 0, -1, 0, half, 0, half, 2 * std::atan(0.5f), right_angle };
    scene_points p;
    std::vector<float> depth(w * h, 2.0f), sure(w * h, 5.0f), rgb(3 * w * h, 0.5f);
    sure[0] = 1.5f;
    scene_add(p, depth, sure, rgb, w, h, first, first);
    t.assert_true("a pixel it is not sure of is left out", p.at.size() == w * h - 1);
    t.assert_true("where a pixel lies", std::fabs(p.at[w * 2 + 4 - 1][0]) < 1e-6f && std::fabs(p.at[w * 2 + 4 - 1][2] - 2) < 1e-6f && std::fabs(p.at[0][0] + 1.5f) < 1e-5f && std::fabs(p.at[0][1] + 1) < 1e-5f);
    p = {};
    scene_add(p, { 2.0f }, { 5.0f }, { 0, 0, 0 }, 1, 1, { 0, 0, 0, 0, half, 0, half, right_angle, right_angle }, first); // its corner: to the left and up by as much as it is far
    const auto turn = scene_turn(second);
    const float seen[3] = { -2, -2, 2 };
    bool same = true;
    for (int c = 0; c < 3; c++) { same = same && std::fabs(p.at[0][c] - (turn[c] * seen[0] + turn[3 + c] * seen[1] + turn[6 + c] * seen[2])) < 1e-5; }
    t.assert_true("a turned camera", same && std::fabs(p.at[0][0] + 2) < 1e-5f && std::fabs(p.at[0][2] + 2) < 1e-5f);

    p = {};
    for (int i = 0; i < 5000; i++) { p.at.push_back({ i % 100 / 400.0f, i / 100 / 200.0f, 0.1f }); p.sure.push_back(3); p.rgb.push_back({ 1, 0, 0 }); }
    p.at.push_back({ 1, 1, 1 }); p.sure.push_back(3); p.rgb.push_back({ 0, 1, 0 });
    const auto cube = scene_cube_of(p);
    t.assert_true("the cube", std::fabs(cube.side - 1.04f) < 1e-5f && std::fabs(cube.from[0] + 0.02f) < 1e-5f);
    const auto cells = scene_cells(p, cube, 2, 64);
    float least = 1;
    for (int i : cells[0]) { for (int j : cells[0]) { if (i != j) { least = std::min(least, std::hypot(p.at[i][0] - p.at[j][0], p.at[i][1] - p.at[j][1])); } } }
    t.assert_true("a full cell keeps points far from each other", cells[0].size() == 64 && cells[7].size() == 1 && cells[7][0] == 5000 && least > 0.02f);
    float row[SCENE_POINT_VALUES], ask[SCENE_CELL_VALUES];
    scene_point_row(p, cube, 16, 5000, row);
    const float place = 2 * 1.02f / 1.04f - 1;
    t.assert_true("a point", row[1] == 1 && std::fabs(row[3] - std::log(3.0f) / (1 + std::log(3.0f))) < 1e-6f && std::fabs(row[4] - place) < 1e-5f && std::fabs(row[7] - std::sin(place * 3.14159265f)) < 1e-4f && std::fabs(row[19] - std::cos(place * 3.14159265f)) < 1e-4f);
    scene_cell_row(2, { 0, 1, 1 }, ask);
    t.assert_true("a cell", ask[0] == -0.5f && ask[1] == 0.5f && std::fabs(ask[4] - std::sin(-1.0f)) < 1e-6f && std::fabs(ask[51] - std::cos(-0.5f)) < 1e-6f);
}

static void test_flito(testing & t) {
    using flito = mtmd_graph_flito;
    const auto alone = [](const std::string & other) {
        std::map<std::string, ggml_tensor *> all { { "v.gen.cutter.bb.norm.weight", nullptr }, { "v.position_embd.weight", nullptr } };
        if (!other.empty()) { all[other] = nullptr; }
        return mtmd_gen_image_runner::cutter_alone(all);
    };
    t.assert_true("a remover alone", alone(""));
    for (const char * model : { "v.gen.flow_shape.x", "v.gen.flow_idol.input_layer.weight", "v.gen.flito_flow.pos_mtx", "v.gen.any_later_model.x" }) {
        t.assert_true(std::string("a 3D model with a remover: ") + model, !alone(model));
    }
    t.assert_true("no remover", !mtmd_gen_image_runner::cutter_alone({ { "v.gen.flito_flow.pos_mtx", nullptr } }));
    // every row lies in one window, comes back from where it was put, and windows of a piece are filled up with rows that count for nothing
    std::vector<float> places;
    for (int i = 0; i < 300; i++) { for (int c = 0; c < 3; c++) { places.push_back(((i * (c == 0 ? 7 : c == 1 ? 13 : 29)) % 64 + 0.5f) / 32.0f - 1.0f); } }
    for (int i = 0; i < 40; i++) { for (float v : { 0.01f, 0.02f, 0.03f }) { places.push_back(v); } } // a full window
    for (float moved : { 0.0f, 0.5f }) {
        const auto w = flito::windows_of(places, moved);
        size_t n = 0, filled = 0;
        bool own = true, same = true;
        for (const auto & p : w.pieces) {
            for (int k = 0; k < p.n_windows; k++) {
                std::vector<int> at;
                for (int i = 0; i < p.n_most; i++, n++) {
                    const int row = w.reads[n];
                    own = own && (row == 340 ? w.mask[n] < -1e20f : w.mask[n] == 0.0f && w.back[row] == (int) n);
                    if (row == 340) { continue; }
                    filled++;
                    std::vector<int> cell;
                    for (int c = 0; c < 3; c++) { cell.push_back((int) std::floor(places[3 * row + c] / 0.25f + moved)); }
                    same = same && (at.empty() || at == cell);
                    at = cell;
                }
            }
        }
        t.assert_true("windows hold every row once", n == w.reads.size() && filled == 340 && own);
        t.assert_true("a window is one cell of space", same);
    }
    const auto w = flito::place_waves({ 0.5f, 0.0f, -1.0f }, 32, 12.0f);
    t.assert_true("waves", w.size() == 195 && w[0] == 0.5f && w[2] == -1.0f && std::fabs(w[3] - std::sin(0.5f)) < 1e-6f && w[35] == 0.0f && std::fabs(w[67] + std::sin(1.0f)) < 1e-6f && std::fabs(w[99] - std::cos(0.5f)) < 1e-6f && w[131] == 1.0f);
    const auto k = flito::time_waves(0.0f, 1.0f);
    t.assert_true("waves of a step", k.size() == 768 && k[0] == 1.0f && k[128] == 0.0f && std::fabs(k[256] - std::cos(1.0f)) < 1e-6f && std::fabs(k[640] - std::sin(1.0f)) < 1e-6f);

    // zeros from the network: Gaussians in the middle of their cell. One is turned, one cannot be seen
    std::vector<float> made(64 * 59, 0.0f);
    made[3 + 3] = 2.0f;                 // the first one: w alone, which is the last of the four
    made[640 + 49] = -20.0f;            // the second one
    made[640 + 1] = 0.25f; made[640 + 4] = 0.75f;
    const auto s = flito::splats_of({ 0.25f, 0.5f, -0.75f }, made);
    t.assert_true("one of 64 is not seen", s.n == 63 && s.places.size() == 189 && s.sh.size() == 63 * 45);
    t.assert_true("place, colour and what changes with the view", s.places[0] == 0.25f && s.places[2] == -0.75f && s.colours[0] == 0.25f && s.sh[0] == 0.75f);
    t.assert_true("w stands first", s.turns[0] == 1.0f && s.turns[1] == 0.0f);
    t.assert_true("size", std::fabs(std::exp(s.sizes[0]) - std::sqrt(0.005 * 0.005 + 0.001 * 0.001)) < 1e-6);
}

struct small_lora { std::string name; int64_t n_in, n_out; float down, up, alpha; const char * end_down, * end_up; };
static bool write_lora(const std::string & path, const std::vector<small_lora> & weights) {
    std::string header;
    std::vector<float> data;
    auto add = [&](const std::string & name, const std::string & shape, int64_t n, const std::function<float(int64_t)> & value) {
        header += (header.empty() ? "{" : ",") + ("\"" + name) + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(4 * data.size()) + "," + std::to_string(4 * (data.size() + n)) + "]}";
        for (int64_t i = 0; i < n; i++) { data.push_back(value(i)); }
    };
    for (const auto & w : weights) { // the second of the two has twice the values, so that rows and columns cannot be exchanged unseen
        add(w.name + w.end_down, "2," + std::to_string(w.n_in), 2 * w.n_in, [&](int64_t i) { return w.down * (float) (i % w.n_in) * (i < w.n_in ? 1 : 2); });
        add(w.name + w.end_up, std::to_string(w.n_out) + ",2", 2 * w.n_out, [&](int64_t i) { return w.up * (float) (i / 2) * (i % 2 ? 2 : 1); });
        if (w.alpha != 0.0f) { add(w.name + "alpha", "", 1, [&](int64_t) { return w.alpha; }); }
    }
    return write_safetensors(path, header + "}", data);
}

static void test_loras(testing & t) {
    const std::string dir = "test-mtmd-lora-", low = dir + "low_noise.gguf", high = dir + "high_noise.gguf", vae = dir + "vae.safetensors";
    const std::vector<small_tensor> network = {
        { "patch_embedding.weight", { 2, 2, 20, 128 } }, { "patch_embedding.bias", { 128 } }, { "text_embedding.0.weight", { 8, 128 } }, { "blocks.0.ffn.0.weight", { 128, 256 }, GGML_TYPE_Q8_0 },
        { "blocks.0.self_attn.q.weight", { 128, 64 }, GGML_TYPE_BF16 }, { "blocks.0.cross_attn.o.weight", { 128, 64 } }, { "blocks.0.self_attn.q.bias", { 64 } },
    };
    std::vector<float> kernels(16 * 16 + 6);
    t.assert_true("model written", write_gguf(low, "wan", network, 0.0f) && write_gguf(high, "wan", network, 0.5f) && write_safetensors(vae,
        R"({"decoder.conv1.weight":{"dtype":"F32","shape":[2,1,3,1,1],"data_offsets":[0,24]},"conv2.weight":{"dtype":"F32","shape":[16,16,1,1,1],"data_offsets":[24,1048]}})", kernels));
    const std::string model = low + "," + high + "," + vae;
    // what one adds to output o, input i: strength * alpha / 2 * down * up * (1 + 2 * 2) * o * i
    const std::string first = dir + "first.safetensors", second = dir + "second_high_noise.safetensors", second_low = dir + "second_low_noise.safetensors", other = dir + "other.safetensors";
    std::remove(second_low.c_str()); // of a run that was stopped
    t.assert_true("LoRAs written",
        write_lora(first, { { "diffusion_model.blocks.0.ffn.0.", 128, 256, 0.5f, 0.25f, 0, "lora_A.weight", "lora_B.weight" }, { "diffusion_model.blocks.0.self_attn.q.", 128, 64, 0.5f, 0.5f, 0, "lora_A.weight", "lora_B.weight" } }) &&
        write_lora(second, { { "transformer.blocks.0.ffn.net.0.proj.", 128, 256, 1.0f, 0.5f, 1.0f, "lora_down.weight", "lora_up.weight" }, { "transformer.blocks.0.attn2.to_out.0.", 128, 64, 1.0f, 1.0f, 4.0f, "lora_down.weight", "lora_up.weight" } }) &&
        write_lora(other, { { "lora_unet_down_blocks_0_attentions_0_proj_in.", 128, 64, 1.0f, 1.0f, 0, "lora_down.weight", "lora_up.weight" } }));

    auto check = [&](const std::string & what, const mtmd_parts & parts, const std::string & name, float add, int64_t n_in, float a) {
        const auto v = values_of(parts, name);
        double most = 0.0, top = 1.0;
        for (size_t k = 0; k < v.size(); k++) {
            const double want = (double) k + add + a * (double) (k / n_in) * (double) (k % n_in);
            most = std::max(most, std::fabs(v[k] - want));
            top  = std::max(top, std::fabs(want));
        }
        t.assert_true(what + " (off by " + std::to_string(most) + " of " + std::to_string(top) + ")", !v.empty() && most <= 0.01 * top); // the types of the weights round
    };
    {   // which network a LoRA is for
        const auto noise = [](const std::string & path, std::vector<std::string> all = {}) { std::string other; const int n = mtmd_noise_of(path, true, all, other); return std::to_string(n) + other; };
        for (const auto & [path, want] : std::map<std::string, std::string>{ { "l/my-style_HIGH.safetensors", "1l/my-style_LOW.safetensors" }, { "low/x_low.safetensors", "-1low/x_high.safetensors" }, { "WAN22-high-fox-v2.st", "1WAN22-low-fox-v2.st" },
                { "fox.safetensors", "0" }, { "high/fox.safetensors", "0" }, { "low-poly.safetensors", "0" }, { "high_quality_v2.safetensors", "0" }, { "highlander.safetensors", "0" }, { "fox-H.st", "0" }, { "a_high_noise.st", "1a_low_noise.st" } }) {
            t.assert_equal("high or low: " + path, want, noise(path));
        }
        t.assert_equal("a letter beside its partner", std::string("1fox-L.st"), noise("fox-H.st", { "fox-H.st", "fox-L.st" }));
        llama_moe_set_opt("lora-low", "a/other_high.safetensors,b/first");
        t.assert_true("-loral counts more than the name", noise("a/other_high.safetensors") == "-1" && noise("b/first.safetensors") == "-1" && noise("x_high.st") == "1x_low.st");
        llama_moe_set_opt("lora-high", "b/first");
        t.assert_equal("given for each of the two", std::string("0"), noise("b/first.safetensors"));
        const auto only = mtmd_parts_open(model + "," + first);
        check("-lorah and -loral: both", only, "v.gen.dit.blocks.0.ffn.0.weight", 0.0f, 128, 0.5f * 0.25f * 5);
        llama_moe_set_opt("lora-low", "");
        llama_moe_set_opt("lora-high", first.c_str());
        const auto high_only = mtmd_parts_open(model + "," + first);
        check("-lorah: the network for high noise", high_only, "v.gen.dit_high.blocks.0.ffn.0.weight", 0.5f, 128, 0.5f * 0.25f * 5);
        check("-lorah: not the other one", high_only, "v.gen.dit.blocks.0.ffn.0.weight", 0.0f, 128, 0.0f);
        llama_moe_set_opt("lora-high", "");
        // networks whose names say nothing, and the other way round
        llama_moe_set_opt("model-high", low.c_str());
        llama_moe_set_opt("model-low", high.c_str());
        check("-mh counts more than the name", mtmd_parts_open(model), "v.gen.dit.blocks.0.ffn.0.weight", 0.5f, 128, 0.0f);
        llama_moe_set_opt("model-high", "");
        llama_moe_set_opt("model-low", "");
    }
    const auto none = mtmd_parts_open(model);
    t.assert_true("no LoRA, nothing to mix", none.mixes.empty());
    t.assert_true("RAM holds a GGUF once, with its LoRAs", pieces_right(none, 1 << 16) && pieces_right(mtmd_parts_open(model + "," + first), 1 << 16));
    check("without a LoRA", none, "v.gen.dit.blocks.0.ffn.0.weight", 0.0f, 128, 0.0f);
    {
        const auto parts = mtmd_parts_open(model + "," + dir + "first:0.8," + second); // the ending may be left out
        const float a = 0.8f * 0.5f * 0.25f * 5, b = 0.5f * 1.0f * 0.5f * 5;
        check("both at once, network for high noise", parts, "v.gen.dit_high.blocks.0.ffn.0.weight", 0.5f, 128, a + b);
        check("network for low noise: the second one is for high noise alone", parts, "v.gen.dit.blocks.0.ffn.0.weight", 0.0f, 128, a);
        check("a weight that only the first one changes", parts, "v.gen.dit_high.blocks.0.self_attn.q.weight", 0.5f, 128, 0.8f * 0.25f * 5);
        check("a weight that only the second one changes, names of diffusers", parts, "v.gen.dit_high.blocks.0.cross_attn.o.weight", 0.5f, 128, 2.0f * 5);
        check("a weight that none changes", parts, "v.gen.dit.blocks.0.cross_attn.o.weight", 0.0f, 128, 0.0f);

        // a whole file read at once, as at the start of the server
        const auto & f = parts.files[1];
        ggml_context_ptr ctx(ggml_init({ f.size + 4 * ggml_tensor_overhead() + 4096, nullptr, false }));
        ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) f.size);
        ggml_backend_buffer_ptr buf(ggml_backend_cpu_buffer_from_ptr(ggml_get_mem_buffer(ctx.get()), ggml_get_mem_size(ctx.get())));
        x->buffer = buf.get();
        parts.read({ { x, f.at } }, ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
        std::vector<float> v(128 * 256);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float((const char *) x->data + (parts.offsets.at("v.gen.dit_high.blocks.0.ffn.0.weight") - f.at), v.data(), v.size());
        t.assert_true("read with its whole file", v == values_of(parts, "v.gen.dit_high.blocks.0.ffn.0.weight"));
    }
    t.assert_true("the second file of a pair is found by itself", write_lora(second_low, { { "blocks.0.ffn.0.", 128, 256, 2.0f, 1.0f, 0, "lora_down.weight", "lora_up.weight" } }));
    check("of the pair the one for low noise", mtmd_parts_open(model + "," + second), "v.gen.dit.blocks.0.ffn.0.weight", 0.0f, 128, 10.0f);
    const std::string gguf = dir + "third.gguf";
    t.assert_true("LoRA as GGUF written", write_gguf(gguf, "llama", { { "blocks.0.cross_attn.o.weight.lora_a", { 128, 1 }, GGML_TYPE_BF16 }, { "blocks.0.cross_attn.o.weight.lora_b", { 1, 64 }, GGML_TYPE_BF16 } }, 0.0f));
    check("a LoRA as GGUF, without its ending", mtmd_parts_open(model + "," + dir + "third:0.5"), "v.gen.dit.blocks.0.cross_attn.o.weight", 0.0f, 128, 0.5f);
    // most of a LoRA's changes are smaller than a level of a packed type: what counts is that their sum arrives
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32 }) {
        const int64_t n_in = 1024, n_out = 256;
        std::vector<float> w(n_in * n_out), down(n_in), up(n_out);
        std::mt19937 rng(7);
        std::normal_distribution<float> normal(0.0f, 0.02f);
        for (auto * v : { &w, &down, &up }) {
            for (auto & x : *v) {
                x = normal(rng);
            }
        }
        std::vector<uint8_t> before(ggml_row_size(type, n_in) * n_out);
        ggml_quantize_chunk(type, w.data(), before.data(), 0, n_out, n_in, nullptr);
        auto floats = [&](const std::vector<uint8_t> & data) {
            std::vector<float> v(w.size());
            if (type == GGML_TYPE_F32) {
                std::memcpy(v.data(), data.data(), data.size());
            } else {
                ggml_get_type_traits(type)->to_float(data.data(), v.data(), v.size());
            }
            return v;
        };
        w = floats(before);
        auto part = [&](const std::vector<float> & values, std::vector<int64_t> shape) {
            mtmd_parts::made m;
            m.values = values, m.shape = shape;
            return m;
        };
        for (const float size : { 0.0f, 0.0005f, 0.01f, 0.5f, 20.0f }) { // of the change against the weights
            const mtmd_parts::mixed m = { type, n_in, n_out, { { part(down, { 1, n_in }), part(up, { n_out, 1 }), size / 0.02f } } };
            auto after = before;
            m.add_to(after);
            const std::string what = std::string(ggml_type_name(type)) + ", LoRA of " + std::to_string(size) + " of the weights";
            if (size == 0.0f) {
                t.assert_true(what + ": nothing changes", after == before);
                continue;
            }
            const auto v = floats(after);
            double sum = 0.0, all = 0.0;
            for (size_t k = 0; k < w.size(); k++) {
                const double d = (double) m.of[0].strength * up[k / n_in] * down[k % n_in];
                sum += (v[k] - (double) w[k]) * d;
                all += d * d;
            }
            t.assert_true(what + ": " + std::to_string(100.0 * sum / all) + " % arrive", std::fabs(sum / all - 1.0) < 0.1);
        }
    }
    {   // a type whose levels are too coarse for a weak LoRA: with lora-bits the weight stays in more bits and has it as it is. Two networks, so the second file's places count too
        auto coarse = network;
        for (auto & w : coarse) {
            if (w.type == GGML_TYPE_Q8_0) { w.type = GGML_TYPE_Q4_0; }
        }
        t.assert_true("model with 4-bit weights written", write_gguf(low, "wan", coarse, 0.0f) && write_gguf(high, "wan", coarse, 0.5f));
        const auto before = mtmd_parts_open(model);
        const size_t packed = before.size;
        for (const char * bits : { "0", "8", "16" }) {
            llama_moe_set_opt("lora-bits", bits);
            const auto parts = mtmd_parts_open(model + "," + dir + "first:0.01");
            for (const std::string net : { "v.gen.dit.", "v.gen.dit_high." }) {
                const std::string name = net + "blocks.0.ffn.0.weight";
                const auto w = values_of(before, name), v = values_of(parts, name);
                double sum = 0.0, all = 0.0;
                for (size_t k = 0; k < w.size(); k++) {
                    const double d = 0.01 * 0.5 * 0.25 * 5 * (double) (k / 128) * (double) (k % 128);
                    sum += ((double) v[k] - w[k]) * d;
                    all += d * d;
                }
                const ggml_type type = ggml_get_tensor(parts.meta.get(), name.c_str())->type;
                const std::string what = std::string("lora-bits=") + bits + ", " + net + " " + ggml_type_name(type) + ": " + std::to_string(100.0 * sum / all) + " % arrive";
                if (bits[0] == '0') {
                    t.assert_true(what, type == GGML_TYPE_Q4_0 && std::fabs(sum / all - 1.0) > 0.1 && parts.size == packed);
                } else {
                    t.assert_true(what, type == (bits[0] == '8' ? GGML_TYPE_Q8_0 : GGML_TYPE_F16) && std::fabs(sum / all - 1.0) < 0.03 && parts.size > packed);
                    t.assert_true("the header has the same type", gguf_get_tensor_type(parts.gguf.get(), gguf_find_tensor(parts.gguf.get(), name.c_str())) == type);
                }
            }
            t.assert_true("a weight without a LoRA stays as it is", parts.offsets.at("v.gen.dit.blocks.0.cross_attn.o.weight") == before.offsets.at("v.gen.dit.blocks.0.cross_attn.o.weight"));
        }
        llama_moe_set_opt("lora-bits", "4");
        t.assert_true("4 bits are refused", parts_refused(model + "," + first));
        llama_moe_set_opt("lora-bits", "0");
    }
    t.assert_true("a LoRA of another model is refused", parts_refused(model + "," + other));
    t.assert_true("other sizes are refused", write_lora(other, { { "blocks.0.ffn.0.", 64, 256, 1.0f, 1.0f, 0, "lora_A.weight", "lora_B.weight" } }) && parts_refused(model + "," + other));
    t.assert_true("other kinds are refused", write_lora(other, { { "blocks.0.ffn.0.", 128, 256, 1.0f, 1.0f, 0, "hada_w1_a", "hada_w1_b" } }) && parts_refused(model + "," + other));
    {   // the vision file of the text encoder beside them, as a model that edits pictures needs it. The files may come in any order
        const std::string eyes = dir + "eyes.gguf";
        ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, false }));
        gguf_context_ptr g(gguf_init_empty());
        gguf_set_val_str (g.get(), "general.architecture", "clip");
        gguf_set_val_str (g.get(), "general.name", "eyes");
        gguf_set_val_bool(g.get(), "clip.has_vision_encoder", true);
        gguf_set_val_str (g.get(), "clip.projector_type", "qwen3vl_merger");
        gguf_set_val_u32 (g.get(), "clip.vision.block_count", 27);
        for (const char * name : { "v.blk.0.ln1.weight", "mm.0.weight" }) {
            ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 40);
            ggml_set_name(x, name);
            for (int i = 0; i < 40; i++) { ((float *) x->data)[i] = (float) i + (name[0] == 'm' ? 100.0f : 0.0f); }
            gguf_add_tensor(g.get(), x);
        }
        t.assert_true("vision file written", gguf_write_to_file(g.get(), eyes.c_str(), false));
        const auto parts = mtmd_parts_open(eyes + "," + model + "," + first);
        const auto str = [&](const char * key) { const int64_t k = gguf_find_key(parts.gguf.get(), key); return std::string(k < 0 ? "" : gguf_get_val_str(parts.gguf.get(), k)); };
        t.assert_true("each part has its own projector", str("clip.projector_type").empty() && str("clip.vision.projector_type") == "qwen3vl_merger" && str("clip.gen.image.projector_type") == "wan");
        t.assert_true("the model keeps its name", str("general.name") == "Wan");
        t.assert_true("the settings of the vision part are there", gguf_find_key(parts.gguf.get(), "clip.vision.block_count") >= 0 && gguf_find_key(parts.gguf.get(), "clip.has_vision_encoder") >= 0);
        t.assert_true("all tensors are in the header", gguf_get_n_tensors(parts.gguf.get()) == (int64_t) parts.offsets.size());
        const auto v = values_of(parts, "mm.0.weight"), w = values_of(parts, "v.blk.0.ln1.weight");
        t.assert_true("its tensors are read from its file", v.size() == 40 && w.size() == 40 && v[39] == 139.0f && w[39] == 39.0f);
        check("the network beside it is read as before", parts, "v.gen.dit_high.blocks.0.cross_attn.o.weight", 0.5f, 128, 0.0f);
        // what llama-cli and the server do with -m: the files say it
        const std::string text = dir + "text.gguf", speak = dir + "speak.gguf", chat = dir + "chat.gguf";
        auto write = [](const std::string & path, const char * arch, const char * has, const char * tmpl) {
            gguf_context_ptr f(gguf_init_empty());
            gguf_set_val_str(f.get(), "general.architecture", arch);
            if (has)  { gguf_set_val_bool(f.get(), has, true); }
            if (tmpl) { gguf_set_val_str(f.get(), "tokenizer.chat_template", tmpl); }
            return gguf_write_to_file(f.get(), path.c_str(), true);
        };
        t.assert_true("text and sound files written", write(text, "kokoro", nullptr, nullptr) && write(chat, "qwen3", nullptr, "x") && write(speak, "clip", "clip.has_gen_audio_encoder", nullptr));
        t.assert_true("a picture model",                 mtmd_models_make(text + "," + model) == MTMD_MAKES_PICTURES);
        t.assert_true("a text model", mtmd_models_make(chat) == MTMD_MAKES_TEXT);
        t.assert_true("a text model that sees",          mtmd_models_make(chat + "," + eyes) == MTMD_MAKES_TEXT);
        t.assert_true("a speech model",                  mtmd_models_make(speak + "," + text) == MTMD_MAKES_SPEECH);
        t.assert_true("a chat model that speaks too",    mtmd_models_make(chat + "," + speak) == MTMD_MAKES_TEXT);
        t.assert_true("a missing file",                  mtmd_models_make(dir + "missing.gguf") == MTMD_MAKES_TEXT);
        for (const auto & f : { text, speak, chat }) { std::remove(f.c_str()); }
        t.assert_true("two vision files are refused", parts_refused(eyes + "," + eyes + "," + model));
        std::remove(eyes.c_str());
    }
    for (const auto & f : { low, high, vae, first, second, second_low, other, gguf }) {
        std::remove(f.c_str());
    }
}

static void test_separate_files(testing & t) {
    t.assert_equal("the other file", std::string("a/Wan-LowNoise-Q4.gguf"), mtmd_noise_other("a/Wan-HighNoise-Q4.gguf"));
    t.assert_equal("folder and name", std::string("HighNoise/w_high_noise_x.gguf"), mtmd_noise_other("LowNoise/w_low_noise_x.gguf"));
    t.assert_equal("capitals", std::string("LOW-NOISE"), mtmd_noise_other("HIGH-NOISE"));
    t.assert_equal("a name without the word stays", std::string("highway-low.gguf"), mtmd_noise_other("highway-low.gguf"));
    t.assert_equal("high", 1, mtmd_noise_level("LowNoise/w_high_noise.gguf"));
    t.assert_equal("low", -1, mtmd_noise_level("w-low-noise.gguf"));
    t.assert_equal("nothing said", 0, mtmd_noise_level("flower.gguf"));
    t.assert_equal("without the word noise", 1, mtmd_noise_level("Wan2_2-I2V-A14B-HIGH_fp8_e4m3fn_scaled_KJ.safetensors"));
    t.assert_equal("its other file", std::string("Wan2_2-I2V-A14B-LOW_fp8_e4m3fn_scaled_KJ.safetensors"), mtmd_noise_other("Wan2_2-I2V-A14B-HIGH_fp8_e4m3fn_scaled_KJ.safetensors"));
    t.assert_equal("low vram is no noise", 0, mtmd_noise_level("model-14b-lowvram.gguf"));
    for (const auto & [name, n] : std::map<std::string, int>{ { "sdxl_lightning_4step.q8_0.gguf", 4 }, { "sdxl_lightning_8step_lora.safetensors", 8 }, { "sd_turbo-f16-q8_0.gguf", 4 }, { "Wan2.2_i2v_14b_high_lighting_fp8_e4m3fn_v3.0.safetensors", 4 }, { "twilight.gguf", 0 }, { "DreamShaper8_LCM.safetensors", 4 },
            { "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors", 4 }, { "WAN-4STEP-GGUF/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf", 0 }, { "my-style-2000-steps.safetensors", 0 },
            { "stable-diffusion-xl-base-1.0-Q8_0.gguf", 0 }, { "falcmine.gguf", 0 }, { "8stepsister.gguf", 0 } }) {
        t.assert_equal("few steps: " + name, n, mtmd_few_steps(name));
    }
    for (const auto & [name, is] : std::map<std::string, bool>{ { "a/mmproj-Wan2.2-TI2V-5B-Turbo-Q8_0.gguf", true }, { "a/Wan2_2-TI2V-5B-Turbo-Q8_0.gguf,b/Wan2.2_VAE.safetensors", true }, { "b/vae.safetensors,wan_turbo.gguf", true },
            { "wan-turbo/Wan2.2-TI2V-5B-Q8_0.gguf", false }, { "a/wan.gguf,b/turbo.safetensors", false }, { "wan2.2_t2v_lightx2v_4step.safetensors", false }, { "z-image-turbo.gguf", false } }) {
        t.assert_equal("new noise in each step: " + name, is, mtmd_wan_new_noise(name));
    }

    const std::string dir = "test-mtmd-parts-";
    const std::string low = dir + "low_noise.gguf", high = dir + "high_noise.gguf", vae = dir + "vae.safetensors", text = dir + "text.gguf";
    const std::vector<small_tensor> network = {
        { "patch_embedding.weight", { 2, 2, 20, 128 } }, { "patch_embedding.bias", { 128 } }, { "text_embedding.0.weight", { 8, 128 } },
        { "blocks.0.ffn.0.weight", { 128, 256 } }, { "blocks.1.ffn.0.weight", { 128, 256 } },
    };
    t.assert_true("networks written", write_gguf(low, "wan", network, 0.0f) && write_gguf(high, "wan", network, 0.5f));
    {
        // one kernel over 3 frames, 1 x 1 pixels, 2 outputs, 1 input; and the 16 x 16 kernel that shows the channels
        const std::string header = R"({"conv2.weight":{"dtype":"F32","shape":[16,16,1,1,1],"data_offsets":[0,1024]},"decoder.conv1.weight":{"dtype":"F32","shape":[2,1,3,1,1],"data_offsets":[1024,1048]}})";
        std::vector<float> data(262);
        for (size_t i = 0; i < data.size(); i++) {
            data[i] = (float) i;
        }
        t.assert_true("VAE written", write_safetensors(vae, header, data));
        gguf_context_ptr g(gguf_init_empty());
        gguf_set_val_str(g.get(), "general.architecture", "t5encoder");
        t.assert_true("text model written", gguf_write_to_file(g.get(), text.c_str(), false));
    }
    const auto given = mtmd_models_sort(vae + "," + text + "," + high);
    t.assert_equal("the text model of the list", text, given.text);
    t.assert_equal("the rest", vae + "," + high, given.media);

    const auto parts = mtmd_parts_open(given.media);
    t.assert_equal("the second network came by its name", (size_t) 2, parts.files.size());
    t.assert_equal("the one for low noise is the first", low, parts.files[0].path);
    auto setting = [&](const char * key) { return gguf_get_val_u32(parts.gguf.get(), gguf_find_key(parts.gguf.get(), key)); };
    t.assert_equal("blocks", 2u, setting("clip.gen.image.block_count"));
    t.assert_equal("width", 128u, setting("clip.gen.image.embedding_length"));
    t.assert_equal("from a picture: more channels", 0.9f, gguf_get_val_f32(parts.gguf.get(), gguf_find_key(parts.gguf.get(), "clip.gen.image.sampling.boundary")));

    const auto bias = values_of(parts, "v.gen.dit_high.patch_embedding.bias"), patch = values_of(parts, "v.gen.dit.patch_embedding.weight");
    t.assert_true("a tensor as it lies in the second file", bias.size() == 128 && bias[3] == 3.5f);
    t.assert_true("patches: channel, column, row", patch.size() == 80 * 128 && patch[1] == 4.0f && patch[20] == 1.0f && patch[40] == 2.0f && patch[80] == 80.0f);
    const auto last = values_of(parts, "v.gen.vae.decoder.conv_in.weight.2");
    t.assert_true("the kernel of the last frame", last.size() == 2 && last[0] == 258.0f && last[1] == 261.0f);
    t.assert_equal("statistics of 16 channels", (size_t) 16, values_of(parts, "v.gen.vae.latent_mean").size());

    {   // the same pair as safetensors, as it is published in 8 bits: one scale for a matrix (fp8), one for each row (the second), names with and without the prefix
        const std::string low8 = dir + "wan_low_noise_fp8_scaled.safetensors", high8 = dir + "wan_high_noise_fp8_scaled.safetensors";
        const auto write = [&](const std::string & path, const std::string & prefix, bool rows, const std::string & type) {
            std::string header = "{\"scaled_fp8\":{\"dtype\":\"F8_E4M3\",\"shape\":[0],\"data_offsets\":[0,0]}", data;
            const auto add = [&](const std::string & name, const std::string & dtype, const std::string & shape, const std::string & bytes) {
                header += ",\"" + prefix + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape + ",\"data_offsets\":[" + std::to_string(data.size()) + "," + std::to_string(data.size() + bytes.size()) + "]}";
                data += bytes;
            };
            const auto floats = [](const std::vector<float> & v) { return std::string((const char *) v.data(), 4 * v.size()); };
            std::vector<float> patch(128 * 20 * 4), row(256);
            for (size_t i = 0; i < patch.size(); i++) { patch[i] = (float) i; }
            for (size_t i = 0; i < row.size(); i++) { row[i] = (float) (1 + i); }
            if (type == "plain") {
                const auto fp8 = [&](const std::string & name, const std::string & shape, size_t n) { std::string v; for (size_t i = 0; i < n; i++) { v += (char) (i % 2 ? 0x40 : 0x38); } add(name, "F8_E4M3", shape, v); };
                fp8("patch_embedding.weight", "[128,20,1,2,2]", patch.size());
                fp8("patch_embedding.bias", "[128]", 128);
                fp8("text_embedding.0.weight", "[128,8]", 128 * 8);
                for (const std::string b : { "blocks.0.", "blocks.1." }) { fp8(b + "ffn.0.weight", "[256,128]", 256 * 128); fp8(b + "ffn.0.bias", "[256]", 256); fp8(b + "modulation", "[1,6,128]", 768); fp8(b + "norm3.weight", "[128]", 128); }
            } else {
                add("patch_embedding.weight", "F32", "[128,20,1,2,2]", floats(patch));
                add("patch_embedding.bias", "F32", "[128]", floats(std::vector<float>(128, 0.5f)));
                const std::string one(1, type == "I8" ? 1 : 0x38), two(1, type == "I8" ? 2 : 0x40); // 1.0 and 2.0
                for (const std::string name : { "text_embedding.0", "blocks.0.ffn.0", "blocks.1.ffn.0" }) {
                    const size_t n_out = name[0] == 't' ? 128 : 256, n_in = name[0] == 't' ? 8 : 128;
                    std::string values;
                    for (size_t i = 0; i < n_out * n_in; i++) { values += i % 2 ? two : one; }
                    add(name + ".weight", type, "[" + std::to_string(n_out) + "," + std::to_string(n_in) + "]", values);
                    if (rows) { add(name + ".weight_scale", "F32", "[" + std::to_string(n_out) + ",1]", floats(std::vector<float>(row.begin(), row.begin() + n_out))); }
                    else      { add(name + ".scale_weight", "F32", "[]", floats({ 3.0f })); add(name + ".scale_input", "F32", "[]", floats({ 9.0f })); }
                }
            }
            header += "}";
            const uint64_t n = header.size();
            std::ofstream f(path, std::ios::binary);
            f.write((const char *) &n, 8);
            f << header << data;
            return f.good();
        };
        t.assert_true("safetensors networks written", write(low8, "", false, "F8_E4M3") && write(high8, "model.diffusion_model.", true, "F8_E4M3"));
        t.assert_true("a network", mtmd_file_kind_of(low8) == MTMD_FILE_NETWORK && mtmd_file_kind_of(high8) == MTMD_FILE_NETWORK);
        const auto st = mtmd_parts_open(high8 + "," + vae);
        t.assert_equal("the other safetensors came by its name", low8, st.files.at(0).path);
        t.assert_equal("the boundary of two networks", 0.9f, gguf_get_val_f32(st.gguf.get(), gguf_find_key(st.gguf.get(), "clip.gen.image.sampling.boundary")));
        t.assert_true("patches of one frame", values_of(st, "v.gen.dit.patch_embedding.weight") == patch);
        const auto close_to = [](const std::vector<float> & v, size_t i, float want) { return i < v.size() && std::fabs(v[i] - want) < 0.01f * want; };
        const auto l = values_of(st, "v.gen.dit.blocks.1.ffn.0.weight"), h = values_of(st, "v.gen.dit_high.blocks.1.ffn.0.weight"), e = values_of(st, "v.gen.dit.text_embedding.0.weight");
        t.assert_true("one scale", close_to(l, 0, 3.0f) && close_to(l, 1, 6.0f) && close_to(l, 128 * 255 + 1, 6.0f));
        t.assert_true("a scale for each row", close_to(h, 0, 1.0f) && close_to(h, 128 * 255 + 1, 512.0f));
        t.assert_true("what embeds the text", close_to(e, 8 * 127, 3.0f));
        t.assert_true("RAM holds what is converted once", pieces_right(st, 1 << 16));
        {   // Wan for 16 frames a second, but the 5B of Wan 2.2, whose latent has 48 values
            ggml_context_ptr small(ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true }));
            t.assert_equal("frames a second", 16.0, mtmd_model_fps(false, ggml_get_tensor(st.meta.get(), "v.gen.dit.patch_embedding.weight")));
            t.assert_equal("of the 5B", 24.0, mtmd_model_fps(false, ggml_new_tensor_2d(small.get(), GGML_TYPE_F16, 192, 8)));
            t.assert_equal("of a model that is no Wan", 24.0, mtmd_model_fps(false, nullptr));
        }
        t.assert_true("no scale is a tensor of the model", !ggml_get_tensor(st.meta.get(), "v.gen.dit.blocks.0.ffn.0.scale_weight") && !ggml_get_tensor(st.meta.get(), "v.gen.dit.scaled_fp8"));
        t.assert_true("int8 with a scale for each row", write(high8, "", true, "I8") && close_to(values_of(mtmd_parts_open(high8 + "," + vae), "v.gen.dit_high.blocks.0.ffn.0.weight"), 128 * 9 + 1, 20.0f));
        {   // all in fp8 without a scale, the small tensors too
            const std::string low_all = dir + "Wan_i2v_14b_low_lighting_fp8.safetensors", high_all = dir + "Wan_i2v_14b_high_lighting_fp8.safetensors";
            t.assert_true("written", write(low_all, "model.diffusion_model.", false, "plain") && write(high_all, "model.diffusion_model.", false, "plain"));
            const auto all = mtmd_parts_open(high_all + "," + vae);
            const auto m = values_of(all, "v.gen.dit_high.blocks.1.ffn.0.weight"), b = values_of(all, "v.gen.dit.blocks.0.ffn.0.bias"), mod = values_of(all, "v.gen.dit.blocks.0.modulation"), p8 = values_of(all, "v.gen.dit.patch_embedding.weight");
            t.assert_true("converted a few rows at a time", std::any_of(all.converted.begin(), all.converted.end(), [](const auto & c) { return c.second.by_rows(); }));
            t.assert_true("its matrix", close_to(m, 0, 1.0f) && close_to(m, 128 * 255 + 1, 2.0f));
            t.assert_true("its bias", b.size() == 256 && b[0] == 1.0f && b[255] == 2.0f);
            t.assert_true("its modulation", mod.size() == 6 * 128 && mod[1] == 2.0f && mod[766] == 1.0f);
            t.assert_true("its patches", p8.size() == 128 * 80 && p8[0] == 1.0f);
            t.assert_true("small tensors keep all their digits", ggml_get_tensor(all.meta.get(), "v.gen.dit.blocks.0.modulation")->type == GGML_TYPE_F32 && ggml_get_tensor(all.meta.get(), "v.gen.dit.blocks.0.ffn.0.bias")->type == GGML_TYPE_F32);
            t.assert_equal("made for few steps", 4u, gguf_get_val_u32(all.gguf.get(), gguf_find_key(all.gguf.get(), "clip.gen.image.sampling.steps")));
            std::remove(low_all.c_str()); std::remove(high_all.c_str());
        }
        t.assert_true("a network of its own, without the other", std::remove(low8.c_str()) == 0 && parts_refused(high8 + "," + vae));
        std::remove(high8.c_str());
    }

    t.assert_true("no VAE", parts_refused(low + "," + high));
    std::remove(high.c_str());
    t.assert_true("the other network is missing", parts_refused(low + "," + vae));
    for (const auto & path : { low, vae, text }) {
        std::remove(path.c_str());
    }
}

// a network of random weights
struct small_network {
    ggml_context_ptr ctx;
    mtmd_gen_image_weights weights;
    mtmd_model model;
    int n_unread = 0; // of the last run
    int window = 0; // rows that a layer with a window reads to each side
    std::map<std::string, int64_t> starts; // the number that an input begins with, where the passes before are not as long

    small_network(int n_embd, int n_head, int n_layer, bool no_alloc) : ctx(ggml_init({ no_alloc ? (size_t) 1 << 21 : (size_t) 1 << 26, nullptr, no_alloc })) {
        model.hparams.n_embd = n_embd; model.hparams.n_head = n_head; model.hparams.n_layer = n_layer; model.hparams.projection_dim = 8; model.hparams.eps = 1e-6f;
    }
    void add(const std::string & name, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ne1);
        if (!t->data) {
            t->data = (void *) 64; // it has its place elsewhere: not a part of the work memory, and nothing computes
        } else for (int64_t i = 0; i < ggml_nelements(t); i++) {
            ((float *) t->data)[i] = 0.2f * std::sin(0.7f * i + 1.3f * weights.size());
        }
        weights[mtmd_tensor_name((name.rfind("token_refiner.", 0) == 0 || name.rfind("condition_proj.", 0) == 0 ? "v.gen.text." : "v.gen.dit.") + name)] = t;
    }
    static size_t work_bytes(ggml_cgraph * gf) {
        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_cpu_buffer_type()));
        size_t res = 0;
        ggml_gallocr_reserve_n_size(alloc.get(), gf, nullptr, nullptr, &res);
        return res;
    }
    static int unread(ggml_cgraph * gf) { // results that nobody reads: they keep their place in VRAM to the end, and the engine reports them
        std::set<const ggml_tensor *> read;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            for (const ggml_tensor * src : ggml_graph_node(gf, i)->src) {
                read.insert(src);
            }
        }
        int n = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            const ggml_tensor * t = ggml_graph_node(gf, i);
            n += !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && !read.count(t);
        }
        return n;
    }
    // the passes [from, to) in one graph. borders: the row behind the last one of each GPU, none: one GPU
    std::vector<float> compute(mtmd_gen_image_graph & g, const std::function<ggml_cgraph * ()> & build, int from, int to, const std::vector<int> & borders) {
        ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        for (int b : borders) {
            g.lanes.push_back({ &weights, b });
        }
        std::map<const ggml_tensor *, int> card;
        g.place = [&](size_t i, ggml_tensor * t) { card[t] = (int) i; };
        ggml_cgraph * gf = build();
        n_unread = unread(gf);
        if (!borders.empty()) { // the order that several GPUs get
            mtmd_lane_order(gf, [&](ggml_tensor * t) { return card.count(t) ? card[t] : -1; });
        }
        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        ggml_gallocr_alloc_graph(alloc.get(), gf);
        for (const char * name : { "inp_latent", "inp_text", "inp_freq", "inp_time", "inp_time_next", "inp_pos", "inp_pos_0", "inp_pos_1", "inp_pos_2",
                "inp_sound", "inp_sound_text", "inp_sound_pos", "inp_time_freq", "inp_angle" }) {
            ggml_tensor * t = ggml_graph_get_tensor(gf, name);
            if (!t) { // Krea 2 has two axes
                continue;
            }
            const int64_t first = std::string(name) == "inp_time" ? 0 : starts.count(name) ? starts[name] : ggml_nelements(t) / (to - from) * from; // each pass has its own numbers
            for (int64_t i = 0; i < ggml_nelements(t); i++) {
                if (t->type == GGML_TYPE_I32) { ((int32_t *) t->data)[i] = (int32_t) ((first + i) * (std::strlen(name) > 8 ? name[8] - '0' + 1 : 911) % (std::strlen(name) > 8 ? 7 : 4099)); } else { ((float *) t->data)[i] = std::cos(0.37f * (first + i)); }
            }
        }
        if (ggml_tensor * t = window > 0 ? ggml_graph_get_tensor(gf, "inp_mask") : nullptr) {
            const auto mask = mtmd_graph_ace::near_rows((int) t->ne[0], window);
            ggml_backend_tensor_set(t, mask.data(), 0, ggml_nbytes(t));
        }
        ggml_backend_graph_compute(backend.get(), gf);
        ggml_tensor * out = ggml_graph_get_tensor(gf, "out");
        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        return res;
    }
    void same(testing & t, const std::string & what, const std::vector<float> & whole, const std::vector<float> & got) const {
        double most = 0.0, largest = 0.0;
        for (size_t i = 0; i < whole.size() && i < got.size(); i++) {
            const double off = std::fabs(got[i] - whole[i]);
            most    = std::isfinite(off) ? std::max(most, off) : INFINITY; // std::max passes over a NaN
            if (std::isinf(most)) { break; }
            largest = std::max(largest, (double) std::fabs(whole[i]));
        }
        t.assert_true(what + ": off by " + std::to_string(most) + " of " + std::to_string(largest), got.size() == whole.size() && largest > 0.0 && most < 1e-4 * largest);
        t.assert_equal(what + ": results that nobody reads", 0, n_unread);
    }
};

// a video network
struct small_wan : small_network {
    int n_tokens;

    small_wan(int n_embd, int n_head, int n_ff, int n_layer, int n_tokens, bool no_alloc) : small_network(n_embd, n_head, n_layer, no_alloc), n_tokens(n_tokens) {
        auto linear = [&](const std::string & name, int n_in, int n_out) { add(name + ".weight", n_in, n_out); add(name + ".bias", n_out); };
        linear("patch_embedding", 64, n_embd);
        linear("text_embedding.0", 8, n_embd);
        linear("text_embedding.2", n_embd, n_embd);
        linear("time_embedding.0", 256, n_embd);
        linear("time_embedding.2", n_embd, n_embd);
        linear("time_projection.1", n_embd, 6 * n_embd);
        linear("head.head", n_embd, 64);
        add("head.modulation", n_embd, 2);
        for (int il = 0; il < n_layer; il++) {
            const std::string name = "blocks." + std::to_string(il);
            for (const char * attn : { ".self_attn", ".cross_attn" }) {
                for (const char * m : { ".q", ".k", ".v", ".o" }) {
                    linear(name + attn + m, n_embd, n_embd);
                }
                add(name + attn + ".norm_q.weight", n_embd);
                add(name + attn + ".norm_k.weight", n_embd);
            }
            linear(name + ".ffn.0", n_embd, n_ff);
            linear(name + ".ffn.2", n_ff, n_embd);
            linear(name + ".norm3", n_embd, 1);
            add(name + ".norm3.bias", n_embd);
            add(name + ".modulation", n_embd, 6);
        }
    }
    size_t bytes(int n_chunks, int n_given) { // of work memory
        mtmd_graph_wan g(model, weights);
        g.n_chunks = n_chunks;
        return work_bytes(g.build_velocity(n_tokens, n_given));
    }
    std::vector<float> run(int n_chunks, int n_given, int from = 0, int to = 1, const std::vector<int> & borders = {}) {
        mtmd_graph_wan g(model, weights);
        g.n_chunks = n_chunks;
        return compute(g, [&] { return g.build_velocity(n_tokens, n_given, to - from); }, from, to, borders);
    }
};

static void test_video_network_in_pieces(testing & t) {
    small_wan w(48, 4, 128, 2, 30, false);
    for (int n_given : { 0, 10 }) { // 10: inside a piece
        const std::string given = ", " + std::to_string(n_given) + " given";
        const auto first = w.run(1, n_given), second = w.run(1, n_given, 1, 2);
        for (int n : { 4, 16 }) {
            w.same(t, "in " + std::to_string(n) + " pieces" + given, first, w.run(n, n_given));
        }
        // with and without the prompt in one graph. The GPUs share the rows of both: one pass each, or a border inside one
        auto both = first;
        both.insert(both.end(), second.begin(), second.end());
        t.assert_true("the passes differ", first != second);
        for (const auto & borders : std::vector<std::vector<int>>{ {}, { 30, 60 }, { 20, 60 }, { 45, 60 }, { 12, 37, 60 } }) {
            for (int n : { 1, 3 }) {
                std::string on;
                for (int b : borders) {
                    on += " " + std::to_string(b);
                }
                w.same(t, "two passes, GPUs up to row" + (on.empty() ? " 60" : on) + ", " + std::to_string(n) + " pieces" + given, both, w.run(n, n_given, 0, 2, borders));
            }
        }
    }
    // Wan 2.2 14B, 832 x 480, 33 frames: a 2 GB card has 1506 MiB for it
    small_wan big(5120, 40, 13824, 2, 14040, true);
    const double mib[3] = { big.bytes(1, 0) / 1048576.0, big.bytes(4, 0) / 1048576.0, big.bytes(16, 0) / 1048576.0 };
    small_wan deep(64, 4, 128, 40, 30, true); // as many layers as Wan 2.2 14B, its graph has to find room
    for (int n : { 4, 16 }) {
        mtmd_graph_wan g(deep.model, deep.weights);
        g.n_chunks = n;
        const int n_nodes = ggml_graph_n_nodes(g.build_velocity(30, 10)); // more than its places: an assert
        t.assert_true("40 layers in " + std::to_string(n) + " pieces: " + std::to_string(n_nodes) + " operations", n_nodes < (n == 4 ? 32768 : 131072));
    }
    t.assert_true("work memory in 1, 4, 16 pieces: " + std::to_string(mib[0]) + ", " + std::to_string(mib[1]) + ", " + std::to_string(mib[2]) + " MiB", mib[1] < 1000.0 && mib[2] <= mib[1]);
}

// Hunyuan3D's shape: a product with the matrices of experts waits for the card, so the two passes come to theirs in turn. One behind the other, the second GPU stood still while the host waited for the first
struct small_vecshape {
    ggml_context_ptr ctx{ ggml_init({ (size_t) 1 << 20, nullptr, true }) };
    mtmd_gen_image_weights weights;
    void add(const std::string & name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) { weights[mtmd_tensor_name("v.gen." + name)] = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, ne0, ne1, ne2); }
    small_vecshape() {
        const std::string top = "vec_flow.", block = top + "layers.0.";
        auto layer = [&](const std::string & name, int from, int to) { add(name + ".weight", from, to); add(name + ".bias", to); };
        layer(top + "x_embedder", 64, 128);
        layer(top + "t_embedder.mlp.0", 128, 128);
        layer(top + "t_embedder.mlp.2", 128, 128);
        layer(top + "out_proj", 128, 64);
        for (const std::string & norm : { block + "norm0", block + "norm1", block + "norm2", top + "output_norm" }) { add(norm + ".weight", 128); add(norm + ".bias", 128); }
        for (const std::string attn : { "self_attn.", "cross_attn." }) {
            const int seen = attn[0] == 'c' ? 1024 : 128;
            add(block + attn + "query.weight", 128, 128);
            add(block + attn + "key.weight", seen, 128);
            add(block + attn + "value.weight", seen, 128);
            add(block + attn + "query_norm.weight", 128);
            add(block + attn + "key_norm.weight", 128);
            layer(block + attn + "output", 128, 128);
        }
        layer(block + "ff.0", 128, 256);
        layer(block + "ff.2", 256, 128);
        add(block + "gate.weight", 128, 8);
        add(block + "experts.0.weight", 128, 256, 8);
        add(block + "experts.0.bias", 256, 8);
        add(block + "experts.2.weight", 256, 128, 8);
        add(block + "experts.2.bias", 128, 8);
    }
};

static void test_passes_stop_in_turn(testing & t) {
    small_vecshape w;
    mtmd_graph_vecshape g(w.weights);
    std::map<const ggml_tensor *, size_t> card;
    g.lanes = { { &w.weights, 1 }, { &w.weights, 2 } };
    g.place = [&](size_t i, ggml_tensor * op) { card[op] = i; };
    ggml_cgraph * gf = g.build_velocity({ 5, 5 });
    std::string order;
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        const ggml_tensor * op = ggml_graph_node(gf, i);
        if (op->op == GGML_OP_MUL_MAT_ID) { order += std::to_string(card.at(op)); }
    }
    t.assert_equal("the experts of two passes", std::string("0101"), order);
}

// the network of FLUX.2 klein: layers with matrices of their own for text and picture, then layers that share them
struct small_flux : small_network {
    int n_text, n_image;

    small_flux(int n_embd, int n_ff, int n_double, int n_single, int n_text, int n_image, bool no_alloc) :
            small_network(n_embd, n_embd / 128, n_double + n_single, no_alloc), n_text(n_text), n_image(n_image) {
        add("img_in.weight", 16, n_embd);
        add("txt_in.weight", 8, n_embd);
        add("time_in.in_layer.weight", 256, n_embd);
        add("time_in.out_layer.weight", n_embd, n_embd);
        add("double_stream_modulation_img.lin.weight", n_embd, 6 * n_embd);
        add("double_stream_modulation_txt.lin.weight", n_embd, 6 * n_embd);
        add("single_stream_modulation.lin.weight", n_embd, 3 * n_embd);
        add("final_layer.adaLN_modulation.1.weight", n_embd, 2 * n_embd);
        add("final_layer.linear.weight", n_embd, 16);
        auto norms = [&](const std::string & name) { add(name + "query_norm.scale", 128); add(name + "key_norm.scale", 128); };
        for (int il = 0; il < n_double; il++) {
            for (const char * of : { ".img_", ".txt_" }) {
                const std::string name = "double_blocks." + std::to_string(il) + of;
                add(name + "attn.qkv.weight", n_embd, 3 * n_embd);
                add(name + "attn.proj.weight", n_embd, n_embd);
                add(name + "mlp.0.weight", n_embd, 2 * n_ff);
                add(name + "mlp.2.weight", n_ff, n_embd);
                norms(name + "attn.norm.");
            }
        }
        for (int il = 0; il < n_single; il++) {
            const std::string name = "single_blocks." + std::to_string(il);
            add(name + ".linear1.weight", n_embd, 3 * n_embd + 2 * n_ff);
            add(name + ".linear2.weight", n_embd + n_ff, n_embd);
            norms(name + ".norm.");
        }
    }
    std::vector<float> run(int n_chunks, int from = 0, int to = 1, const std::vector<int> & borders = {}) {
        mtmd_graph_flux g(model, weights);
        g.n_chunks = n_chunks;
        return compute(g, [&] { return g.build_velocity(n_text, n_image, to - from); }, from, to, borders);
    }
};

static void test_flux_network_in_pieces(testing & t) {
    small_flux w(256, 96, 2, 2, 12, 20, false);
    const auto first = w.run(1), second = w.run(1, 1, 2);
    t.assert_equal("values: the picture alone", (size_t) 16 * 20, first.size());
    t.assert_true("the passes differ", first != second);
    for (int n : { 2, 4, 16 }) {
        w.same(t, "in " + std::to_string(n) + " pieces", first, w.run(n));
    }
    auto both = first;
    both.insert(both.end(), second.begin(), second.end());
    for (const auto & borders : std::vector<std::vector<int>>{ {}, { 32, 64 }, { 12, 64 }, { 7, 64 }, { 20, 64 }, { 45, 64 }, { 5, 37, 64 }, { 9, 12, 40, 64 } }) { // inside the text, behind it, inside the picture
        for (int n : { 1, 3 }) {
            std::string on;
            for (int b : borders) {
                on += " " + std::to_string(b);
            }
            w.same(t, "two passes, GPUs up to row" + (on.empty() ? " 64" : on) + ", " + std::to_string(n) + " pieces", both, w.run(n, 0, 2, borders));
        }
    }
    for (const auto & borders : std::vector<std::vector<int>>{ { 16, 32 }, { 22, 32 }, { 3, 12, 32 } }) {
        w.same(t, "one pass, " + std::to_string(borders.size()) + " GPUs, the first one up to row " + std::to_string(borders[0]), first, w.run(1, 0, 1, borders));
    }
    // FLUX.2 klein 4B, 1024 x 1024 pixels
    small_flux big(3072, 9216, 5, 20, 512, 4096, true);
    double mib[3];
    for (int i = 0; i < 3; i++) {
        mtmd_graph_flux g(big.model, big.weights);
        g.n_chunks = 1 << 2 * i;
        mib[i] = small_network::work_bytes(g.build_velocity(512, 4096)) / 1048576.0;
    }
    t.assert_true("work memory in 1, 4, 16 pieces: " + std::to_string(mib[0]) + ", " + std::to_string(mib[1]) + ", " + std::to_string(mib[2]) + " MiB", mib[1] < 0.6 * mib[0] && mib[2] <= mib[1]);
}

struct small_flux3 : small_network {
    int n_text, n_image, n_given = 0;

    small_flux3(int n_embd, int n_ff, int n_early, int n_both, int n_text, int n_image) : small_network(n_embd, n_embd / 128, n_early + n_both, false), n_text(n_text), n_image(n_image) {
        add("emb_in.image.weight", 16, n_embd);
        add("emb_in.image_cond.weight", 16, n_embd);
        add("txt_in.weight", 8, n_embd);
        for (const char * name : { "time_in", "ref_time_in" }) {
            add(name + std::string(".in_layer.weight"), 256, n_embd);
            add(name + std::string(".out_layer.weight"), n_embd, n_embd);
        }
        for (const char * name : { "early_stream_modulations.image", "early_stream_modulations.image_cond", "single_stream_modulations.image_cond", "early_stream_modulations.txt", "single_stream_modulations.image", "single_stream_modulations.txt" }) {
            add(name + std::string(".lin.weight"), n_embd, 3 * n_embd);
        }
        add("final_layer.image.adaLN_modulation.1.weight", n_embd, 2 * n_embd);
        add("final_layer.image.linear.weight", n_embd, 16);
        auto block = [&](const std::string & name) {
            for (const char * of : { ".q_proj", ".k_proj", ".v_proj", ".attn_out" }) {
                add(name + of + ".weight", n_embd, n_embd);
            }
            add(name + ".mlp_in.weight", n_embd, 2 * n_ff);
            add(name + ".mlp_out.weight", n_ff, n_embd);
            add(name + ".norm.query_norm.scale", 128);
            add(name + ".norm.key_norm.scale", 128);
        };
        for (int il = 0; il < n_early; il++) {
            block("txt_mode_blocks." + std::to_string(il));
            block("content_mode_blocks.image." + std::to_string(il));
            block("content_mode_blocks.image_cond." + std::to_string(il));
        }
        for (int il = 0; il < n_both; il++) {
            block("single_blocks." + std::to_string(il));
        }
    }
    std::vector<float> run(int n_chunks, int from = 0, int to = 1, const std::vector<int> & borders = {}) {
        mtmd_graph_flux3 g(model, weights);
        g.n_chunks = n_chunks;
        g.n_given = n_given;
        return compute(g, [&] { return g.build_velocity(n_text, n_image, to - from); }, from, to, borders);
    }
};

static void test_flux3_network_in_pieces(testing & t) {
    small_flux3 w(256, 96, 2, 2, 12, 20);
    const auto first = w.run(1), second = w.run(1, 1, 2);
    t.assert_equal("values: the picture alone", (size_t) 16 * 20, first.size());
    t.assert_true("the passes differ", first != second);
    for (int n : { 2, 4, 16 }) {
        w.same(t, "in " + std::to_string(n) + " pieces", first, w.run(n));
    }
    w.n_given = 7;
    const auto with = w.run(1), with_second = w.run(1, 1, 2);
    t.assert_true("given pictures change it", with != first);
    auto with_both = with;
    with_both.insert(with_both.end(), with_second.begin(), with_second.end());
    for (int n : { 2, 5 }) { w.same(t, "given pictures in " + std::to_string(n) + " pieces", with, w.run(n)); }
    for (const auto & borders : std::vector<std::vector<int>>{ {}, { 32, 64 }, { 15, 64 }, { 5, 17, 64 } }) {
        w.same(t, "given pictures, two passes, " + std::to_string(borders.size()) + " GPUs", with_both, w.run(3, 0, 2, borders));
    }
    w.n_given = 0;
    auto both = first;
    both.insert(both.end(), second.begin(), second.end());
    for (const auto & borders : std::vector<std::vector<int>>{ {}, { 32, 64 }, { 12, 64 }, { 7, 64 }, { 20, 64 }, { 45, 64 }, { 5, 37, 64 }, { 9, 12, 40, 64 } }) { // inside the text, behind it, inside the picture
        for (int n : { 1, 3 }) {
            w.same(t, "two passes, " + std::to_string(borders.size()) + " GPUs, the first one up to row " + std::to_string(borders.empty() ? 64 : borders[0]) + ", " + std::to_string(n) + " pieces", both, w.run(n, 0, 2, borders));
        }
    }
    // without joint layers the picture knows nothing of the text, with one it does. The last layer gives keys and values of the text
    for (int n_both : { 0, 1 }) {
        small_flux3 a(256, 96, 2, n_both, 12, 20), b(256, 96, 2, n_both, 12, 20);
        ggml_tensor * m = b.weights.at("v.gen.dit.txt_in.weight");
        for (int64_t i = 0; i < ggml_nelements(m); i++) {
            ((float *) m->data)[i] *= i % 3;
        }
        t.assert_true("other text, " + std::to_string(n_both) + " joint layers", (a.run(1) == b.run(1)) == (n_both == 0));
    }
}

// the network of Krea 2: a small transformer joins the layers of the text model, the layers behind it have fewer heads for keys and values than for queries
struct small_krea : small_network {
    static constexpr int n_layers_text = 3;
    int n_text, n_image;

    small_krea(int n_embd, int n_head_kv, int n_ff, int n_layer, int n_text, int n_image, bool no_alloc) :
            small_network(n_embd, n_embd / 128, n_layer, no_alloc), n_text(n_text), n_image(n_image) {
        model.hparams.projection_dim = n_layers_text * 256;
        auto linear = [&](const std::string & name, int n_in, int n_out) { add(name + ".weight", n_in, n_out); add(name + ".bias", n_out); };
        linear("first", 16, n_embd);
        linear("tmlp.0", 256, n_embd);
        linear("tmlp.2", n_embd, n_embd);
        linear("tproj.1", n_embd, 6 * n_embd);
        linear("txtmlp.1", 256, n_embd);
        linear("txtmlp.3", n_embd, n_embd);
        linear("last.linear", n_embd, 16);
        add("last.norm.scale", n_embd);
        add("last.modulation.lin", n_embd, 2);
        add("txtmlp.0.scale", 256);
        add("txtfusion.projector.weight", n_layers_text);
        auto layer = [&](const std::string & name, int width, int width_kv, int ff) {
            add(name + ".attn.wq.weight", width, width);
            add(name + ".attn.wk.weight", width, width_kv);
            add(name + ".attn.wv.weight", width, width_kv);
            add(name + ".attn.wo.weight", width, width);
            add(name + ".attn.gate.weight", width, width);
            add(name + ".attn.qknorm.qnorm.scale", 128);
            add(name + ".attn.qknorm.knorm.scale", 128);
            add(name + ".mlp.gate.weight", width, ff);
            add(name + ".mlp.up.weight", width, ff);
            add(name + ".mlp.down.weight", ff, width);
            add(name + ".prenorm.scale", width);
            add(name + ".postnorm.scale", width);
        };
        for (int i = 0; i < 2; i++) {
            layer("txtfusion.layerwise_blocks." + std::to_string(i), 256, 256, 96);
            layer("txtfusion.refiner_blocks." + std::to_string(i), 256, 256, 96);
        }
        for (int il = 0; il < n_layer; il++) {
            layer("blocks." + std::to_string(il), n_embd, 128 * n_head_kv, n_ff);
            add("blocks." + std::to_string(il) + ".mod.lin", 6 * n_embd);
        }
    }
    std::vector<float> run(int n_chunks, int from = 0, int to = 1, const std::vector<int> & borders = {}) {
        mtmd_graph_krea g(model, weights);
        g.n_chunks = n_chunks;
        return compute(g, [&] { return g.build_velocity(n_text, n_image, to - from); }, from, to, borders);
    }
};

struct small_ideogram : small_network {
    int n_text, n_image, n_given = 0;

    small_ideogram(int n_embd, int n_ff, int n_layer, int n_text, int n_image, bool no_alloc) : small_network(n_embd, n_embd / 256, n_layer, no_alloc), n_text(n_text), n_image(n_image) {
        const int n_states = 13 * 8;
        model.hparams.projection_dim = n_states;
        auto linear = [&](const std::string & name, int n_in, int n_out) { add(name + ".weight", n_in, n_out); add(name + ".bias", n_out); };
        linear("input_proj", 16, n_embd);
        linear("ref_latent_proj", 64, n_embd);
        linear("llm_cond_proj", n_states, n_embd);
        linear("t_embedding.mlp_in", n_embd, n_embd);
        linear("t_embedding.mlp_out", n_embd, n_embd);
        linear("adaln_proj", n_embd, 64);
        linear("final_layer.linear", n_embd, 16);
        linear("final_layer.adaln_modulation", 64, n_embd);
        add("llm_cond_norm.weight", n_states);
        add("embed_image_indicator.weight", n_embd, 2);
        add("reference_latent_indicator.weight", n_embd, 2);
        for (int il = 0; il < n_layer; il++) {
            const std::string name = "layers." + std::to_string(il);
            linear(name + ".adaln_modulation", 64, 4 * n_embd);
            add(name + ".attention.qkv.weight", n_embd, 3 * n_embd);
            add(name + ".attention.o.weight", n_embd, n_embd);
            add(name + ".attention.norm_q.weight", 256);
            add(name + ".attention.norm_k.weight", 256);
            add(name + ".feed_forward.w1.weight", n_embd, n_ff);
            add(name + ".feed_forward.w2.weight", n_ff, n_embd);
            add(name + ".feed_forward.w3.weight", n_embd, n_ff);
            for (const char * norm : { ".attention_norm1", ".attention_norm2", ".ffn_norm1", ".ffn_norm2" }) {
                add(name + norm + ".weight", n_embd);
            }
        }
    }
    std::vector<float> run(int n_chunks, int from = 0, int to = 1, const std::vector<int> & borders = {}) {
        mtmd_graph_ideogram g(model, weights);
        g.n_chunks = n_chunks;
        g.n_given = n_given;
        return compute(g, [&] { return g.build_velocity(n_text, n_image, to - from); }, from, to, borders);
    }
};

struct small_z_image : small_network {
    int n_text, n_image;

    small_z_image(int n_embd, int n_ff, int n_layer, int n_text, int n_image, bool ming = false) : small_network(n_embd, n_embd / 128, n_layer, false), n_text(n_text), n_image(n_image) {
        model.hparams.projection_dim = ming ? n_embd : 8;
        auto linear = [&](const std::string & name, int n_in, int n_out) { add(name + ".weight", n_in, n_out); add(name + ".bias", n_out); };
        linear("x_embedder", 16, n_embd);
        linear("cap_embedder.1", 8, n_embd);
        linear("t_embedder.mlp.0", 256, 64);
        linear("t_embedder.mlp.2", 64, 32);
        linear("final_layer.linear", n_embd, 16);
        linear("final_layer.adaLN_modulation.1", 32, n_embd);
        add("cap_embedder.0.weight", 8);
        if (!ming) {
            add("cap_pad_token", n_embd);
            add("x_pad_token", n_embd);
        }
        auto layer = [&](const std::string & name, bool with_time) {
            if (with_time) { linear(name + ".adaLN_modulation.0", 32, 4 * n_embd); }
            add(name + ".attention.qkv.weight", n_embd, 3 * n_embd);
            add(name + ".attention.out.weight", n_embd, n_embd);
            add(name + ".attention.q_norm.weight", 128);
            add(name + ".attention.k_norm.weight", 128);
            add(name + ".feed_forward.w1.weight", n_embd, n_ff);
            add(name + ".feed_forward.w2.weight", n_ff, n_embd);
            add(name + ".feed_forward.w3.weight", n_embd, n_ff);
            for (const char * norm : { ".attention_norm1", ".attention_norm2", ".ffn_norm1", ".ffn_norm2" }) { add(name + norm + ".weight", n_embd); }
        };
        for (int i = 0; i < 2; i++) {
            layer("context_refiner." + std::to_string(i), false);
            layer("noise_refiner." + std::to_string(i), true);
        }
        for (int il = 0; il < n_layer; il++) { layer("layers." + std::to_string(il), true); }
    }
    std::vector<float> run(int n_chunks, int from = 0, int to = 1, const std::vector<int> & borders = {}) {
        mtmd_graph_z_image g(model, weights);
        g.n_chunks = n_chunks;
        return compute(g, [&] { return g.build_velocity(n_text, n_image, to - from); }, from, to, borders);
    }
};

struct small_moss_image : small_network {
    int n_text, n_image;
    std::vector<int> n_texts;

    small_moss_image(int n_embd, int n_ff, int n_layer, int n_text, int n_image) : small_network(n_embd, n_embd / 128, n_layer, false), n_text(n_text), n_image(n_image) {
        model.hparams.projection_dim = 8;
        auto linear = [&](const std::string & name, int n_in, int n_out) { add(name + ".weight", n_in, n_out); add(name + ".bias", n_out); };
        linear("video_embedder", 16, n_embd);
        linear("text_embedder.proj", 8, n_embd);
        linear("time_embedding.0", 256, n_embd);
        linear("time_embedding.2", n_embd, n_embd);
        linear("shared_block_modulation", n_embd, 6 * n_embd);
        linear("video_head_modulation", n_embd, 2 * n_embd);
        add("final_norm_video.weight", n_embd);
        add("final_linear_video.weight", n_embd, 16);
        auto norms = [&](const std::string & name) {
            for (const char * norm : { ".norm1", ".norm2" })   { add(name + norm + ".weight", n_embd); }
            for (const char * norm : { ".q_norm", ".k_norm" }) { add(name + norm + ".weight", 128); }
        };
        for (int i = 0; i < 2; i++) {
            const std::string name = "text_embedder.blocks." + std::to_string(i);
            norms(name);
            linear(name + ".qkv", n_embd, 3 * n_embd);
            linear(name + ".proj", n_embd, n_embd);
            linear(name + ".ffn_up", n_embd, n_ff);
            linear(name + ".ffn_gate", n_embd, n_ff);
            linear(name + ".ffn_down", n_ff, n_embd);
        }
        for (int il = 0; il < n_layer; il++) {
            const std::string name = "layers." + std::to_string(il);
            norms(name);
            add(name + ".proj.qkv.weight", n_embd, 3 * n_embd);
            add(name + ".proj.o.weight", n_embd, n_embd);
            add(name + ".proj.ffn_up_gate.weight", n_embd, 2 * n_ff);
            add(name + ".proj.ffn_down.weight", n_ff, n_embd);
        }
    }
    std::vector<float> run(int n_chunks, int from = 0, int to = 1, const std::vector<int> & borders = {}, int first_pass = -1) {
        mtmd_graph_moss_image g(model, weights);
        g.n_chunks = n_chunks;
        g.first_pass = first_pass < 0 ? from : first_pass;
        g.n_texts = n_texts;
        return compute(g, [&] { return g.build_velocity(n_text, n_image, to - from); }, from, to, borders);
    }
};

// MiniMax H3: 96 values of a token, of the sound 32. The first layer has whole matrices, the others the product of two narrow ones
struct small_h3 : small_network {
    int n_text, n_given, n_sound, n_clip;

    small_h3(int n_embd, int n_head, int n_ff, int n_layer, int n_text, int n_given, int n_sound, int n_clip, bool no_alloc) :
            small_network(n_embd, n_head, n_layer, no_alloc), n_text(n_text), n_given(n_given), n_sound(n_sound), n_clip(n_clip) {
        const int wide = 128 * n_head;
        auto linear = [&](const std::string & name, int n_in, int n_out) { add(name + ".weight", n_in, n_out); add(name + ".bias", n_out); };
        auto product = [&](const std::string & name, int n_in, int n_out, bool narrow) {
            if (narrow) { add(name + ".down.weight", n_in, 24); add(name + ".up.weight", 24, n_out); } else { add(name + ".weight", n_in, n_out); }
        };
        linear("video_patch_proj", 96, n_embd);
        linear("audio_patch_proj", 32, n_embd);
        linear("condition_proj", 40, n_embd);
        for (const char * name : { "time_embedder", "endpoint_time_embedder" }) {
            linear(std::string(name) + ".proj_in", 256, n_embd);
            linear(std::string(name) + ".proj_out", n_embd, 16);
        }
        add("hyperflow_gate", 1);
        add("rope.inv_freq", 16);
        auto layer = [&](const std::string & name, bool narrow) {
            if (narrow) {
                for (const char * x : { "q", "k", "v" }) { product(name + ".attn." + x + "_proj", n_embd, wide, true); }
            } else {
                add(name + ".attn.qkv_proj.weight", n_embd, 3 * wide);
            }
            product(name + ".attn.out_proj", wide, n_embd, narrow);
            product(name + ".mlp.fc1", n_embd, 2 * n_ff, narrow);
            product(name + ".mlp.fc2", n_ff, n_embd, narrow);
            add(name + ".attn.q_norm.weight", 128); add(name + ".attn.k_norm.weight", 128);
            add(name + ".norm1.weight", n_embd); add(name + ".norm2.weight", n_embd);
        };
        layer("token_refiner.blocks.0", false);
        layer("token_refiner.blocks.1", false);
        add("token_refiner.final_norm.weight", n_embd);
        for (int il = 0; il < n_layer; il++) {
            layer("blocks." + std::to_string(il), il > 0);
            linear("blocks." + std::to_string(il) + ".adaln_proj.linear", 16, 18 * n_embd);
        }
        add("final_layer.norm.weight", n_embd);
        linear("final_layer.adaln_proj.linear", 16, 2 * n_embd);
        linear("final_layer.video_out", n_embd, 96);
        linear("final_layer.audio_out", n_embd, 32);
    }
    std::vector<float> run(int n_chunks, int from = 0, int to = 1, const std::vector<int> & borders = {}) {
        mtmd_graph_h3 g(model, weights);
        g.n_chunks = n_chunks;
        return compute(g, [&] { return g.build_velocity(n_text, n_given, n_sound, n_clip, to - from); }, from, to, borders);
    }
};

// LTX 2.5: no biases in the feed-forward, and the rows of the first frame get a learned vector
struct small_ltx : small_network {
    int n_image, n_given, n_first, n_sound;

    small_ltx(int n_embd, int n_layer, int n_image, int n_given, int n_first, int n_sound = 0) : small_network(n_embd, n_embd / 128, n_layer, false), n_image(n_image), n_given(n_given), n_first(n_first), n_sound(n_sound) {
        auto linear = [&](const std::string & name, int n_in, int n_out, bool bias = true) { add(name + ".weight", n_in, n_out); if (bias) { add(name + ".bias", n_out); } };
        linear("patchify_proj", 128, n_embd);
        linear("proj_out", n_embd, 128);
        add("keyframes_abs_pos_embedding", n_embd);
        add("scale_shift_table", n_embd, 2);
        for (const auto & [name, n] : std::map<std::string, int>{ { "adaln_single", 9 }, { "prompt_adaln_single", 2 } }) {
            linear(name + ".emb.linear_1", 256, n_embd);
            linear(name + ".emb.linear_2", n_embd, n_embd);
            linear(name + ".linear", n_embd, n * n_embd);
        }
        for (int il = 0; il < n_layer; il++) {
            const std::string name = "transformer_blocks." + std::to_string(il);
            for (const std::string attn : { name + ".attn1", name + ".attn2" }) {
                for (const char * x : { ".to_q", ".to_k", ".to_v", ".to_out.0" }) { linear(attn + x, n_embd, n_embd); }
                linear(attn + ".to_gate_logits", n_embd, n_embd / 128);
                add(attn + ".q_norm.weight", n_embd); add(attn + ".k_norm.weight", n_embd);
            }
            linear(name + ".ff.net.0.proj", n_embd, 96, false);
            linear(name + ".ff.net.2", 96, n_embd, false);
            add(name + ".scale_shift_table", n_embd, 9);
            add(name + ".prompt_scale_shift_table", n_embd, 2);
        }
        if (n_sound == 0) {
            return;
        }
        const int n = n_embd / 2, n_head = n_embd / 128; // the half that makes the sound
        linear("audio_patchify_proj", 128, n);
        linear("audio_proj_out", n, 128);
        add("audio_scale_shift_table", n, 2);
        for (const auto & [name, width, many] : std::vector<std::tuple<std::string, int, int>>{ { "audio_adaln_single", n, 9 }, { "audio_prompt_adaln_single", n, 2 }, { "av_ca_audio", n, 4 },
                { "av_ca_video", n_embd, 4 }, { "av_ca_a2v_gate_adaln_single", n_embd, 1 }, { "av_ca_v2a_gate_adaln_single", n, 1 } }) {
            linear(name + ".emb.linear_1", 256, width);
            linear(name + ".emb.linear_2", width, width);
            linear(name + ".linear", width, many * width);
        }
        for (int il = 0; il < n_layer; il++) {
            const std::string name = "transformer_blocks." + std::to_string(il);
            for (const auto & [attn, from, to] : std::vector<std::tuple<std::string, int, int>>{ { ".audio_attn1", n, n }, { ".audio_attn2", n, n }, { ".audio_to_video_attn", n, n_embd }, { ".video_to_audio_attn", n_embd, n } }) {
                linear(name + attn + ".to_q", to, n);
                linear(name + attn + ".to_k", from, n);
                linear(name + attn + ".to_v", from, n);
                linear(name + attn + ".to_out.0", n, to);
                linear(name + attn + ".to_gate_logits", to, n_head);
                add(name + attn + ".q_norm.weight", n); add(name + attn + ".k_norm.weight", n);
            }
            linear(name + ".audio_ff.net.0.proj", n, 96);
            linear(name + ".audio_ff.net.2", 96, n);
            add(name + ".audio_scale_shift_table", n, 9);
            add(name + ".audio_prompt_scale_shift_table", n, 2);
            add(name + ".scale_shift_table_a2v_ca_audio", n, 5);
            add(name + ".scale_shift_table_a2v_ca_video", n_embd, 5);
        }
    }
    std::vector<float> run(int n_chunks, const std::vector<int> & borders = {}, int from = 0, int to = 1) {
        mtmd_graph_ltx g(model, weights);
        g.n_chunks = n_chunks;
        g.n_first  = n_first;
        g.n_sound  = n_sound;
        return compute(g, [&] { return g.build_velocity(n_image, n_given, to - from); }, from, to, borders);
    }
};

static void test_ltx_network_in_pieces(testing & t) {
    small_ltx w(256, 2, 24, 0, 8);
    const auto first = w.run(1);
    t.assert_equal("values: the clip", (size_t) 128 * 24, first.size());
    for (int n : { 2, 3, 4, 16 }) { // pieces that end in the first frame, with it and behind it
        w.same(t, "in " + std::to_string(n) + " pieces", first, w.run(n));
    }
    for (const auto & borders : std::vector<std::vector<int>>{ { 12, 24 }, { 8, 24 }, { 5, 24 }, { 4, 13, 24 } }) {
        for (int n : { 1, 3 }) {
            w.same(t, std::to_string(borders.size()) + " GPUs, the first one up to row " + std::to_string(borders[0]) + ", " + std::to_string(n) + " pieces", first, w.run(n, borders));
        }
    }
    // the bias of the matrix before it, given as the vector of all rows, makes the same clip
    w.n_first = 0;
    const auto without = w.run(1);
    t.assert_true("the rows of the first frame are told that they are", first != without);
    ggml_tensor * v = w.weights.at("v.gen.dit.keyframes_abs_pos_embedding"), * bias = w.weights.at("v.gen.dit.patchify_proj.bias");
    for (int64_t i = 0; i < ggml_nelements(v); i++) { ((float *) v->data)[i] = ((float *) bias->data)[i]; ((float *) bias->data)[i] = 0.0f; }
    w.n_first = 24;
    w.same(t, "the learned vector is added to a row", without, w.run(1));
}

// clip and sound read each other in every layer, however the clip is cut and shared
static void test_ltx_network_with_sound(testing & t) {
    static constexpr int n_sound = 5; // half a row of the clip's width is left over
    small_ltx w(256, 2, 24, 0, 8, n_sound);
    const auto first = w.run(1);
    t.assert_equal("values: the sound, then the clip", (size_t) 128 * (n_sound + 24), first.size());
    t.assert_true("they are numbers", std::all_of(first.begin(), first.end(), [](float v) { return std::isfinite(v); }));
    for (int n : { 2, 3, 16 }) {
        w.same(t, "in " + std::to_string(n) + " pieces", first, w.run(n));
    }
    for (const auto & borders : std::vector<std::vector<int>>{ { 12, 24 }, { 5, 24 }, { 4, 13, 24 } }) {
        for (int n : { 1, 3 }) {
            w.same(t, std::to_string(borders.size()) + " GPUs, the first one up to row " + std::to_string(borders[0]) + ", " + std::to_string(n) + " pieces", first, w.run(n, borders));
        }
    }
    auto changed = [&](const char * name, bool clip) { // by other values of this matrix in the first layer
        ggml_tensor * x = w.weights.at(mtmd_tensor_name(std::string("v.gen.dit.transformer_blocks.0.") + name));
        std::vector<float> kept((float *) x->data, (float *) x->data + ggml_nelements(x));
        for (size_t i = 0; i < kept.size(); i++) { ((float *) x->data)[i] *= 1.0f + 0.5f * (i % 3); }
        const auto v = w.run(1);
        std::copy(kept.begin(), kept.end(), (float *) x->data);
        const size_t at = 128 * n_sound;
        return clip ? !std::equal(v.begin() + at, v.end(), first.begin() + at) : !std::equal(v.begin(), v.begin() + at, first.begin());
    };
    t.assert_true("the clip hears the sound", changed("audio_attn1.to_v.weight", true) && changed("audio_to_video_attn.to_v.weight", true));
    t.assert_true("the sound sees the clip", changed("attn1.to_v.weight", false) && changed("video_to_audio_attn.to_v.weight", false));
}

// a sound decoder with few channels
struct small_sound : small_network {
    small_sound() : small_network(128, 1, 0, false) {}
    void add(const std::string & name, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) {
        small_network::add("sound", ne0, ne1 * ne2 * ne3);
        ggml_tensor * x = weights["v.gen.dit.sound"];
        weights.erase("v.gen.dit.sound");
        weights["v.gen.sound." + name] = ggml_reshape_4d(ctx.get(), x, ne0, ne1, ne2, ne3);
        for (int64_t i = 0; i < ggml_nelements(x); i++) { ((float *) x->data)[i] = 0.3f * std::sin(0.7f * i + 0.1f * weights.size()) / std::sqrt((float) ne1); }
    }
    void conv(const std::string & name, int k, int n_in, int n_out) { add(name + ".weight", k, n_in, n_out); add(name + ".bias", n_out); }
    void wave(const std::string & name, int n) { add(name + ".act.alpha", n); add(name + ".act.beta", n); }
    // [steps, n_in] to [steps * all rates, n_out], with `width` channels behind the first matrix and half of them behind each rate
    void voice(const std::string & of, int n_in, int width, const std::vector<int> & kernels, int n_out) {
        conv(of + "conv_pre", 7, n_in, width);
        for (int i = 0, n = width / 2; i < (int) kernels.size(); i++, n /= 2) {
            const std::string up = of + "ups." + std::to_string(i) + ".0";
            add(up + ".weight", kernels[i], n, 2 * n); add(up + ".bias", n);
            for (int j = 0; j < 3; j++) {
                const std::string name = of + "resblocks." + std::to_string(3 * i + j);
                for (int l = 0; l < 3; l++) {
                    conv(name + ".convs1." + std::to_string(l), 3 + 4 * j, n, n); conv(name + ".convs2." + std::to_string(l), 3 + 4 * j, n, n);
                    wave(name + ".activations." + std::to_string(2 * l), n); wave(name + ".activations." + std::to_string(2 * l + 1), n);
                }
            }
        }
        wave(of + "activation_post", width >> kernels.size());
        add(of + "conv_post.weight", 7, width >> kernels.size(), n_out);
    }
};

// how many waves x + b * sin(a * x)^2 a graph has, -1 when the five steps of one do not stand side by side: then no kernel does them in one go
static int waves_of(ggml_cgraph * gf) {
    int n = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        if (ggml_graph_node(gf, i)->op != GGML_OP_SIN) { continue; }
        const ggml_op ops[] = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };
        for (int j = 0; j < 5; j++) { if (i == 0 || i + 3 >= ggml_graph_n_nodes(gf) || ggml_graph_node(gf, i - 1 + j)->op != ops[j]) { return -1; } }
        n++;
    }
    return n;
}

static void test_ltx_sound(testing & t) {
    small_sound w;
    w.add("latent_mean", 128); w.add("latent_std", 128); w.add("up", 7, 2); w.add("down", 12); w.add("up3", 15, 3); w.add("stft", 512, 1, 514); w.add("mel_basis", 257, 64);
    auto conv = [&](const std::string & name, int k, int n_in, int n_out) { w.add(name + ".weight", k, k, n_in, n_out); w.add(name + ".bias", n_out); };
    auto resnet = [&](const std::string & name, int n_in, int n_out) {
        conv(name + ".conv1", 3, n_in, n_out); conv(name + ".conv2", 3, n_out, n_out);
        if (n_in != n_out) { conv(name + ".nin_shortcut", 1, n_in, n_out); }
    };
    conv("conv_in", 3, 8, 16);
    resnet("mid.block_1", 16, 16); resnet("mid.block_2", 16, 16);
    for (int level = 2, n_in = 16; level >= 0; level--) {
        const std::string up = "up." + std::to_string(level);
        const int n = 4 << level;
        for (int i = 0; i < 3; i++) { resnet(up + ".block." + std::to_string(i), i == 0 ? n_in : n, n); }
        if (level > 0) { conv(up + ".upsample.conv", 3, n, n); }
        n_in = n;
    }
    conv("conv_out", 3, 4, 2);
    w.voice("first.", 128, 128, { 11, 4, 4, 4, 4, 4 }, 2);
    w.voice("second.", 128, 64, { 12, 11, 4, 4, 4 }, 2);
    mtmd_graph_ltx_sound g(w.weights);
    int n_waves = 0;
    const auto sound = w.compute(g, [&] { ggml_cgraph * gf = g.build(3); n_waves = waves_of(gf); return gf; }, 0, 1, {});
    t.assert_true("one kernel does each wave", n_waves > 0);
    t.assert_equal("values of both channels", (size_t) 2 * 480 * 9, sound.size());
    t.assert_true("they are numbers", std::all_of(sound.begin(), sound.end(), [](float v) { return std::isfinite(v) && std::fabs(v) <= 1.0f; }));
}

// the sound decoder of ACE-Step with few channels: parts with the frames around them that a value depends on give the sound of one piece
static void test_ace_sound(testing & t) {
    small_sound w;
    const std::vector<int> strides = { 10, 6, 4, 4, 2 };
    w.conv("decoder.conv1", 7, 64, 64);
    int n = 64;
    for (size_t i = 0; i < strides.size(); i++, n /= 2) {
        const std::string name = "decoder.block." + std::to_string(i);
        w.add(name + ".snake1.alpha", n); w.add(name + ".snake1.beta", n);
        w.add(name + ".conv_t1.weight", 2 * strides[i], n / 2, n); w.add(name + ".conv_t1.bias", n / 2);
        for (int j = 1; j <= 3; j++) {
            const std::string unit = name + ".res_unit" + std::to_string(j);
            for (const char * snake : { ".snake1", ".snake2" }) { w.add(unit + snake + ".alpha", n / 2); w.add(unit + snake + ".beta", n / 2); }
            w.conv(unit + ".conv1", 7, n / 2, n / 2); w.conv(unit + ".conv2", 1, n / 2, n / 2);
        }
    }
    w.add("decoder.snake1.alpha", n); w.add("decoder.snake1.beta", n); w.add("decoder.conv2.weight", 7, n, 2);
    auto run = [&](int from, int to) {
        mtmd_graph_ace_sound g(w.weights);
        ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        ggml_cgraph * gf = g.build(to - from);
        t.assert_true("one kernel does each wave", waves_of(gf) > 0);
        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        ggml_gallocr_alloc_graph(alloc.get(), gf);
        ggml_tensor * x = ggml_graph_get_tensor(gf, "inp_latent");
        for (int64_t i = 0; i < ggml_nelements(x); i++) { ((float *) x->data)[i] = std::sin(0.37f * (i + 64 * from)); }
        ggml_backend_graph_compute(backend.get(), gf);
        ggml_tensor * out = ggml_graph_get_tensor(gf, "out");
        return std::vector<float>((float *) out->data, (float *) out->data + ggml_nelements(out));
    };
    const mtmd_graph_ace_sound g(w.weights);
    const int each = g.n_per_frame(), around = g.n_around(), n_frames = 3 * around + 5;
    t.assert_equal("values of a latent frame", 1920, each);
    const auto whole = run(0, n_frames);
    t.assert_equal("values of both channels", (size_t) 2 * each * n_frames, whole.size());
    const auto part = run(5, n_frames);
    float most = 0.0f, loud = 0.0f;
    for (int channel = 0; channel < 2; channel++) {
        for (int i = (5 + around) * each; i < n_frames * each; i++) {
            const float a = whole[(size_t) channel * n_frames * each + i], b = part[(size_t) channel * (n_frames - 5) * each + i - 5 * each];
            most = std::max(most, std::fabs(a - b));
            loud = std::max(loud, std::fabs(a));
        }
    }
    t.assert_true("a part is the same as the piece of the whole", loud > 0.0f && most <= 1e-4f * loud);
}

// the network of ACE-Step: every second layer reads the rows near to each, all read the texts
struct small_ace : small_network {
    static constexpr int n_rows = 40, n_text = 6;
    small_ace(int n_embd, int n_head, int n_layer) : small_network(n_embd, n_head, n_layer, false) {
        window = 7;
        auto linear = [&](const std::string & name, int n_in, int n_out) { add(name + ".weight", n_in, n_out); add(name + ".bias", n_out); };
        linear("condition_embedder", 8, n_embd);
        linear("proj_in.1", 6 * 64, n_embd);
        add("silence", 64, 2 * n_rows + 6);
        for (const std::string name : { "time_embed", "time_embed_r" }) {
            linear(name + ".linear_1", 256, n_embd);
            linear(name + ".linear_2", n_embd, n_embd);
            linear(name + ".time_proj", n_embd, 6 * n_embd);
        }
        for (int il = 0; il < n_layer; il++) {
            const std::string name = "layers." + std::to_string(il);
            add(name + ".scale_shift_table", n_embd, 6);
            for (const char * norm : { ".self_attn_norm", ".cross_attn_norm", ".mlp_norm" }) { add(name + norm + ".weight", n_embd); }
            for (const char * attn : { ".self_attn", ".cross_attn" }) {
                for (const char * m : { ".q_proj", ".k_proj", ".v_proj", ".o_proj" }) { add(name + attn + m + ".weight", n_embd, n_embd); }
                for (const char * m : { ".q_norm", ".k_norm" }) { add(name + attn + m + ".weight", n_embd / n_head); }
            }
            add(name + ".mlp.gate_proj.weight", n_embd, 2 * n_embd);
            add(name + ".mlp.up_proj.weight", n_embd, 2 * n_embd);
            add(name + ".mlp.down_proj.weight", 2 * n_embd, n_embd);
        }
        add("norm_out.weight", n_embd);
        add("scale_shift_table", n_embd, 2);
        add("proj_out.1.weight", 128, n_embd);
        add("proj_out.1.bias", 64);
    }
    std::vector<float> run(const std::vector<int> & borders = {}) {
        mtmd_graph_ace g(model, weights);
        return compute(g, [&] { return g.build_velocity(n_rows, n_text); }, 0, 1, borders);
    }
};

static void test_ace_network_on_gpus(testing & t) {
    small_ace w(64, 4, 4);
    const auto whole = w.run();
    t.assert_equal("values", (size_t) 128 * small_ace::n_rows, whole.size());
    for (const auto & borders : std::vector<std::vector<int>>{ { 20, 40 }, { 3, 40 }, { 33, 40 }, { 9, 25, 40 } }) {
        w.same(t, std::to_string(borders.size()) + " GPUs, the first one up to row " + std::to_string(borders[0]), whole, w.run(borders));
    }
    w.window = 40;
    t.assert_true("the window matters", w.run() != whole);
}

// ACE-Step: what the prompt says to its text model, and the rows that a layer with a window reads
static void test_ace_texts(testing & t) {
    const auto a = music_texts_of("slow jazz\nwith a piano\n\n  [Verse 1]\nit rains\n", 30);
    t.assert_true("the description", a.about.find("# Caption\nslow jazz\nwith a piano\n\n# Metas\n") != std::string::npos && a.about.find("- duration: 30 seconds\n<|endoftext|>\n<|endoftext|>") != std::string::npos);
    t.assert_equal("the lyrics", std::string("# Languages\nunknown\n\n# Lyric\n[Verse 1]\nit rains<|endoftext|><|endoftext|>"), a.lyrics);
    const auto b = music_texts_of("a loud [live] band", 10);
    t.assert_true("a bracket inside a line begins no lyrics", b.about.find("a loud [live] band") != std::string::npos && b.lyrics.find("[Instrumental]") != std::string::npos);
    const auto c = music_texts_of("slow jazz [Verse 1] it rains / all day [Chorus] oh", 10);
    t.assert_true("lyrics on one line", c.about.find("# Caption\nslow jazz\n") != std::string::npos && c.lyrics.find("\n[Verse 1]\nit rains\nall day [Chorus]\noh<") != std::string::npos);
    t.assert_true("nothing at all", music_texts_of("", 10).lyrics.find("[Instrumental]") != std::string::npos && music_texts_of("\n  \n", 10).lyrics.find("[Instrumental]") != std::string::npos);
    t.assert_equal("a song for YuE 2", std::string("[Tags]\nslow jazz\n[Lyrics]\n[Verse 1]\nit rains\nall day"), music_song_of("slow jazz [Verse 1] it rains / all day"));
    t.assert_equal("one that is in its form", std::string("[Tags]\na / b\n[Lyrics]\n[x] y"), music_song_of("[Tags]\na / b\n[Lyrics]\n[x] y"));
    const int n = mtmd_graph_ace::window + 3;
    const auto mask = mtmd_graph_ace::near_rows(n);
    int n_far = 0;
    for (ggml_fp16_t v : mask) { n_far += std::isinf(ggml_fp16_to_fp32(v)); }
    t.assert_equal("only the pairs further apart than the window are closed", 2 * (2 + 1), n_far);
}

// its two files: the convolutions over two frames become matrices over a row, a direction and its length one weight
static void test_separate_files_ace(testing & t) {
    const std::string net = "test-gen-image-ace.gguf", sound = "test-gen-image-ace-sound.gguf";
    const auto B = GGML_TYPE_BF16;
    write_gguf(net, "acestep-dit", {
        { "decoder.proj_in.1.weight", { 2, 6, 4 }, B }, { "decoder.proj_out.1.weight", { 2, 3, 4 }, B },
        { "decoder.layers.0.self_attn.q_proj.weight", { 4, 8 } }, { "decoder.layers.0.self_attn.q_norm.weight", { 4 } }, { "decoder.layers.0.mlp.gate_proj.weight", { 4, 8 } },
        { "encoder.text_projector.weight", { 4, 4 } }, { "silence_latent", { 3, 5 } }, { "tokenizer.x", { 4 } },
    }, 1.0f);
    t.assert_true("a model that is not made for few steps is refused", parts_refused(net + "," + sound));
    {
        gguf_context_ptr g(gguf_init_empty());
        gguf_set_val_str(g.get(), "general.architecture", "acestep-dit");
        gguf_set_val_bool(g.get(), "acestep.is_turbo", true);
        gguf_set_val_u32(g.get(), "acestep.sliding_window", 128);
        ggml_context * meta = nullptr;
        gguf_context_ptr old(gguf_init_from_file(net.c_str(), { false, &meta }));
        ggml_context_ptr keep(meta);
        for (ggml_tensor * x = ggml_get_first_tensor(meta); x; x = ggml_get_next_tensor(meta, x)) {
            if (gguf_find_tensor(old.get(), x->name) >= 0) { gguf_add_tensor(g.get(), x); }
        }
        const std::string made = net + ".new";
        t.assert_true("file written", gguf_write_to_file(g.get(), made.c_str(), false));
        old.reset();
        std::remove(net.c_str());
        std::rename(made.c_str(), net.c_str());
    }
    t.assert_true("file written", write_gguf(sound, "acestep-vae", {
        { "decoder.conv1.weight_v", { 2, 1, 2 }, B }, { "decoder.conv1.weight_g", { 1, 1, 2 }, B }, { "decoder.snake1.alpha", { 1, 2, 1 }, B }, { "decoder.snake1.beta", { 1, 2, 1 }, B },
        { "encoder.x", { 4 }, B },
    }, 1.0f));
    try {
        const auto parts = mtmd_parts_open(net + "," + sound);
        const auto in = values_of(parts, "v.gen.dit.proj_in.1.weight"), out = values_of(parts, "v.gen.dit.proj_out.1.weight"), v = values_of(parts, "v.gen.sound.decoder.conv1.weight");
        bool ok = in.size() == 48 && out.size() == 24;
        for (int h = 0; ok && h < 4; h++) { for (int p = 0; p < 2; p++) {
            for (int c = 0; c < 6; c++) { ok = ok && in[h * 12 + p * 6 + c] == (float) (h * 12 + c * 2 + p) + 1.0f; }
            for (int c = 0; c < 3; c++) { ok = ok && out[h * 6 + p * 3 + c] == (float) (h * 6 + c * 2 + p) + 1.0f; }
        } }
        t.assert_true("frame, then channel", ok);
        t.assert_true("lengths 1 and 2", v.size() == 4 && std::fabs(std::hypot(v[0], v[1]) - 1.0f) < 1e-2f && std::fabs(std::hypot(v[2], v[3]) - 2.0f) < 1e-2f && std::fabs(v[1] / v[0] - 2.0f) < 1e-2f);
        const auto alpha = values_of(parts, "v.gen.sound.decoder.snake1.alpha"), beta = values_of(parts, "v.gen.sound.decoder.snake1.beta");
        t.assert_true("the waves", alpha.size() == 2 && std::fabs(alpha[1] - std::exp(2.0f)) < 1e-4f && beta.size() == 2 && std::fabs(beta[0] - std::exp(-1.0f)) < 1e-5f);
        t.assert_true("one frame of silence for the voice", values_of(parts, "v.gen.text.silence") == std::vector<float>({ 1.0f, 2.0f, 3.0f }));
        t.assert_true("what is not read stays out", !ggml_get_tensor(parts.meta.get(), "v.gen.sound.encoder.x"));
    } catch (const std::exception & e) {
        t.assert_true(e.what(), false);
    }
    std::remove(net.c_str());
    std::remove(sound.c_str());
}

// published NVFP4 numbers: the blocks hold what the formula of the publisher gives, less the scale of the matrix
static void test_nvfp4_tiles(testing & t) {
    const int64_t n_experts = 2, n_rows = 256, n = 512, n_groups = n / 16;
    std::vector<uint8_t> values(n_experts * n_rows * n / 2), scales(n_experts * n_rows * n_groups);
    std::mt19937 random(1);
    for (auto & v : values) { v = (uint8_t) random(); }
    for (auto & v : scales) { v = (uint8_t) (random() % 0x77 + 1); }
    const std::string path = "test-gen-image-nvfp4.bin";
    std::ofstream(path, std::ios::binary).write((const char *) scales.data(), scales.size()).write((const char *) values.data(), values.size());
    mtmd_parts::made m;
    m.path = path; m.from = scales.size(); m.scales = 0; m.how = mtmd_parts::made::NVFP4; m.shape = { n_experts, n_rows, n }; m.to = GGML_TYPE_NVFP4;
    const auto bytes = m.bytes();
    std::remove(path.c_str());
    t.assert_equal("as many bytes as in the file", values.size() + scales.size(), bytes.size());
    std::vector<float> got(n_experts * n_rows * n);
    ggml_get_type_traits(GGML_TYPE_NVFP4)->to_float(bytes.data(), got.data(), (int64_t) got.size());
    static const float level[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    int64_t wrong = 0;
    size_t at = 0; // the scales one after the other, as they are written: tile rows, tile columns, 32 rows, 4 of the 128, 4 columns
    for (int64_t e = 0; e < n_experts; e++) {
        for (int64_t R = 0; R < n_rows / 128; R++) { for (int64_t C = 0; C < n_groups / 4; C++) { for (int64_t r = 0; r < 32; r++) { for (int64_t a = 0; a < 4; a++) { for (int64_t c = 0; c < 4; c++) {
            const uint8_t s = scales[at++];
            const float scale = s >> 3 ? std::ldexp(1.0f + (s & 7) / 8.0f, (s >> 3) - 7) : std::ldexp((float) (s & 7), -9);
            const int64_t row = R * 128 + a * 32 + r, group = C * 4 + c;
            for (int64_t i = 0; i < 16; i++) {
                const int64_t k = (e * n_rows + row) * n + group * 16 + i;
                const uint8_t v = i % 2 == 0 ? values[k / 2] >> 4 : values[k / 2] & 15;
                wrong += got[k] != scale * (v & 8 ? -level[v & 7] : level[v & 7]);
            }
        } } } } }
    }
    t.assert_equal("values that differ", (int64_t) 0, wrong);
}

// Stable Audio 3: lengths, noise levels, and its decoder in parts, which give the sound of one piece
static void test_stable_audio(testing & t) {
    using sa = mtmd_graph_stable_audio;
    t.assert_equal("whole seconds", 11, sa::seconds_of(126));
    t.assert_equal("12.5 frames are one", 10, sa::seconds_of(125));
    for (int s : { 1, 5, 6, 7, 190, 384 }) { t.assert_equal("seconds that were asked for", s, sa::seconds_of(mtmd_gen_music_frames(s))); }
    t.assert_equal("latent frames of 10 s and 6 more, an even number", 174, sa::latent_frames(10));
    const auto levels = sa::levels(8);
    t.assert_true("noise levels", levels.size() == 8 && levels[0] == 1.0f && std::fabs(levels[4] - 0.890903f) < 1e-5f && std::fabs(levels[7] - 0.273885f) < 1e-5f);
    const auto waves = sa::waves(0.25f);
    t.assert_true("waves: half a turn and 10000 turns in 1", waves.size() == 256 && std::fabs(waves[0] - std::cos(0.7853982f)) < 1e-6f && std::fabs(waves[128] - std::sin(0.7853982f)) < 1e-6f && std::fabs(waves[127] - 1.0f) < 0.01f);

    small_sound w;
    auto matrix = [&](const std::string & name, int n_in, int n_out, bool bias) { w.add(name + ".weight", n_in, n_out); if (bias) { w.add(name + ".bias", n_out); } };
    auto curve  = [&](const std::string & name, int n) { w.add(name + ".alpha", 1); w.add(name + ".gamma", n); w.add(name + ".beta", n); };
    w.add("running_std", 1); w.add("dec.new_tokens", 128);
    matrix("in_proj", 256, 128, true); matrix("dec.mapping", 128, 512, true);
    for (int il = 0; il < 2; il++) {
        const std::string name = "dec." + std::to_string(il) + ".";
        curve(name + "pre_norm", 128); curve(name + "ff_norm", 128); curve(name + "self_attn.q_norm", 64); curve(name + "self_attn.k_norm", 64);
        matrix(name + "self_attn.to_qkv", 128, 640, false); matrix(name + "self_attn.to_out", 128, 128, false);
        matrix(name + "ff.proj", 128, 192, true); matrix(name + "ff.out", 96, 128, true);
    }
    std::mt19937 random(1); // waves as weights are of rank 2: nearly nothing of the input would pass
    auto draw = [&]() { return (float) random() / (float) random.max() * 2.0f - 1.0f; };
    for (auto & [name, x] : w.weights) {
        const float scale = x->ne[1] > 1 ? 2.0f / std::sqrt((float) x->ne[0]) : 1.0f;
        for (int64_t i = 0; i < ggml_nelements(x); i++) { ((float *) x->data)[i] = scale * draw(); }
    }
    std::vector<float> latent(256 * 9);
    for (float & v : latent) { v = draw(); }
    mtmd_model model;
    auto run = [&](int from, int to) {
        sa g(model, w.weights);
        ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        ggml_cgraph * gf = g.build_sound(to - from);
        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        ggml_gallocr_alloc_graph(alloc.get(), gf);
        ggml_tensor * x = ggml_graph_get_tensor(gf, "inp_latent"), * pos = ggml_graph_get_tensor(gf, "inp_pos"), * m = ggml_graph_get_tensor(gf, "inp_mask");
        std::memcpy(x->data, latent.data() + 256 * from, ggml_nbytes(x));
        for (int64_t i = 0; i < ggml_nelements(pos); i++) { ((int32_t *) pos->data)[i] = (int32_t) i; }
        const auto mask = sa::near_rows(to - from);
        t.assert_equal("the mask has the size of the graph", ggml_nbytes(m), mask.size() * sizeof(mask[0]));
        std::memcpy(m->data, mask.data(), ggml_nbytes(m));
        ggml_backend_graph_compute(backend.get(), gf);
        ggml_tensor * out = ggml_graph_get_tensor(gf, "out");
        return std::vector<float>((float *) out->data, (float *) out->data + ggml_nelements(out));
    };
    const int around = sa(model, w.weights).n_around(), n = 9, each = sa::n_each;
    t.assert_equal("two layers reach two frames", 2, around);
    const auto whole = run(0, n), part = run(3, n);
    t.assert_equal("values of both channels", (size_t) 2 * each * n, whole.size());
    float inside = 0.0f, before = 0.0f, loud = 0.0f;
    for (int channel = 0; channel < 2; channel++) {
        for (int i = 3 * each; i < n * each; i++) {
            const float a = whole[(size_t) channel * n * each + i], d = std::fabs(a - part[(size_t) channel * (n - 3) * each + i - 3 * each]);
            float & most = i < (3 + around) * each ? before : inside;
            most = std::max(most, d);
            loud = std::max(loud, std::fabs(a));
        }
    }
    t.assert_true("a part is the same as the piece of the whole", loud > 0.0f && inside <= 1e-3f * loud);
    t.assert_true("nearer to its border it is not", before > 2.0f * inside);
}

// The two layers of attention in front of the sound decoder of MAGI 2, by its published formulas
static constexpr int MS_D = 64, MS_N = 5, MS_FF = 256;
static void test_magi_sound(testing & t) {
    struct layers : mtmd_graph_magi_sound {
        using mtmd_graph_magi_sound::mtmd_graph_magi_sound;
        ggml_cgraph * build() {
            make_room(1, 2);
            ggml_tensor * out = nullptr;
            lane_rows = MS_N;
            on_lane(0, [&](int, int) { out = before(input(GGML_TYPE_F32, "inp_latent", MS_D, MS_N)); });
            return finish(out);
        }
    };
    constexpr int d = MS_D, n = MS_N, n_ff = MS_FF, n_head = d / 32;
    ggml_context_ptr ctx(ggml_init({ (size_t) 1 << 24, nullptr, false }));
    mtmd_gen_image_weights weights;
    std::map<std::string, std::vector<float>> v;
    std::mt19937 rng(3);
    std::normal_distribution<float> normal(0.0f, 0.2f);
    auto add = [&](const std::string & name, int64_t a, int64_t b = 1) {
        std::vector<float> values(a * b);
        for (float & x : values) { x = normal(rng); }
        v[name] = values;
        ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, a, b);
        std::memcpy(w->data, values.data(), ggml_nbytes(w));
        weights[mtmd_tensor_name("v.gen.sound." + name)] = w;
    };
    add("std", d); add("mean", d);
    for (int il = 0; il < 2; il++) {
        const std::string name = "transformers.layers." + std::to_string(il) + ".";
        add(name + "pre_norm.gamma", d); add(name + "ff_norm.gamma", d);
        add(name + "self_attn.to_qkv.weight", d, 3 * d); add(name + "self_attn.to_out.weight", d, d);
        add(name + "ff.ff.0.proj.weight", d, 2 * n_ff); add(name + "ff.ff.0.proj.bias", 2 * n_ff);
        add(name + "ff.ff.2.weight", n_ff, d); add(name + "ff.ff.2.bias", d);
    }
    std::vector<float> latent(d * n);
    for (float & x : latent) { x = 5.0f * normal(rng); }

    auto product = [&](const std::string & name, const std::vector<float> & x, int in, int out) {
        const auto & m = v.at(name);
        std::vector<float> y(out * n, 0.0f);
        for (int r = 0; r < n; r++) { for (int o = 0; o < out; o++) { for (int i = 0; i < in; i++) { y[r * out + o] += m[o * in + i] * x[r * in + i]; } } }
        return y;
    };
    auto normed = [&](const std::string & name, const std::vector<float> & x) {
        std::vector<float> y(x.size());
        for (int r = 0; r < n; r++) {
            double mean = 0, var = 0;
            for (int i = 0; i < d; i++) { mean += x[r * d + i] / (double) d; }
            for (int i = 0; i < d; i++) { var += (x[r * d + i] - mean) * (x[r * d + i] - mean) / d; }
            for (int i = 0; i < d; i++) { y[r * d + i] = (float) ((x[r * d + i] - mean) / std::sqrt(var + 1e-5)) * v.at(name)[i]; }
        }
        return y;
    };
    std::vector<float> x(latent);
    for (int i = 0; i < d * n; i++) { x[i] = x[i] * v.at("std")[i % d] + v.at("mean")[i % d]; }
    for (int il = 0; il < 2; il++) {
        const std::string name = "transformers.layers." + std::to_string(il) + ".";
        const auto qkv = product(name + "self_attn.to_qkv.weight", normed(name + "pre_norm.gamma", x), d, 3 * d);
        std::vector<float> got(d * n, 0.0f);
        for (int h = 0; h < n_head; h++) {
            auto value = [&](int kind, int r, int i) { return qkv[r * 3 * d + kind * d + h * 32 + i]; };
            auto turned = [&](int kind, int r, int i) { // value i turns with i + 16
                const double a = r * std::pow(10000.0, -(i % 16) / 16.0);
                return value(kind, r, i) * std::cos(a) + (i < 16 ? -value(kind, r, i + 16) : value(kind, r, i - 16)) * std::sin(a);
            };
            for (int q = 0; q < n; q++) {
                double share[n], sum = 0;
                for (int k = 0; k < n; k++) {
                    double s = 0;
                    for (int i = 0; i < 32; i++) { s += turned(0, q, i) * turned(1, k, i); }
                    sum += share[k] = std::exp(s / std::sqrt(32.0));
                }
                for (int k = 0; k < n; k++) { for (int i = 0; i < 32; i++) { got[q * d + h * 32 + i] += (float) (share[k] / sum) * value(2, k, i); } }
            }
        }
        got = product(name + "self_attn.to_out.weight", got, d, d);
        for (int i = 0; i < d * n; i++) { x[i] += got[i]; }
        const auto both = product(name + "ff.ff.0.proj.weight", normed(name + "ff_norm.gamma", x), d, 2 * n_ff);
        std::vector<float> gated(n_ff * n);
        for (int r = 0; r < n; r++) {
            for (int i = 0; i < n_ff; i++) {
                const float a = both[r * 2 * n_ff + i] + v.at(name + "ff.ff.0.proj.bias")[i], g = both[r * 2 * n_ff + n_ff + i] + v.at(name + "ff.ff.0.proj.bias")[n_ff + i];
                gated[r * n_ff + i] = a * g / (1.0f + std::exp(-g));
            }
        }
        got = product(name + "ff.ff.2.weight", gated, n_ff, d);
        for (int i = 0; i < d * n; i++) { x[i] += got[i] + v.at(name + "ff.ff.2.bias")[i % d]; }
    }

    layers g(weights);
    ggml_cgraph * gf = g.build();
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_gallocr_ptr place(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
    ggml_gallocr_alloc_graph(place.get(), gf);
    std::memcpy(ggml_graph_get_tensor(gf, "inp_latent")->data, latent.data(), latent.size() * sizeof(float));
    for (int i = 0; i < n; i++) { ((int32_t *) ggml_graph_get_tensor(gf, "inp_pos")->data)[i] = i; }
    ggml_backend_graph_compute(backend.get(), gf);
    const float * out = (const float *) ggml_graph_get_tensor(gf, "out")->data;
    double diff = 0, all = 0;
    for (int i = 0; i < d * n; i++) { diff += (out[i] - x[i]) * (out[i] - x[i]); all += x[i] * x[i]; }
    printf("MAGI 2, sound: difference from the plain formulas %.2e of the values\n", std::sqrt(diff / all));
    t.assert_true("the layers of attention give what the formulas give", std::sqrt(diff / all) < 1e-4);
}

static void test_read_beside_a_move(testing & t) {
    ggml_context_ptr ctx(ggml_init({ 1 << 16, nullptr, true }));
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);
    char in_ram[128], on_card[128];
    w->data = in_ram;
    std::vector<std::pair<ggml_tensor *, size_t>> places = { { w, 7 } };
    const auto own = mtmd_tensors_of_their_own(places);
    w->data = on_card; // another thread takes the weight to the card
    t.assert_true("the read still writes to the RAM", places[0].first->data == in_ram && places[0].second == 7 && ggml_nbytes(places[0].first) == ggml_nbytes(w));
}

static void test_layers_rolling(testing & t) {
    std::vector<int> layers(36);
    std::iota(layers.begin(), layers.end(), 2);
    t.assert_true("all fit: none", mtmd_layers_rolling(layers, 7, 254, 254).empty());
    const auto some = mtmd_layers_rolling(layers, 7, 254, 230);
    t.assert_equal("24 are missing: 4 layers of 7, and the place that they share", 5, (int) some.size());
    t.assert_true("the others and that place fit", 254 - 7 * (int) some.size() + 7 <= 230);
    bool apart = true;
    for (size_t i = 1; i < some.size(); i++) { apart = apart && some[i] - some[i - 1] >= 7; }
    t.assert_true("as far from each other as they can be", apart && some[0] >= 2 && some.back() <= 37 && some[0] + 38 - some.back() >= 7);
    t.assert_equal("a little is missing: two take turns", 2, (int) mtmd_layers_rolling(layers, 7, 254, 253).size());
    t.assert_equal("hardly any RAM: every one", 36, (int) mtmd_layers_rolling(layers, 7, 254, 3).size());
    // two cards with 6 places, 2 of them to land: 4 stay, those that RAM has no room for, and the fifth has the place in RAM alone
    auto left = [&](const std::vector<int> & fixed) { return std::count_if(some.begin(), some.end(), [&](int il) { return std::find(fixed.begin(), fixed.end(), il) == fixed.end(); }); };
    auto apart_by = [](const std::vector<int> & v) { int res = 99; for (size_t i = 1; i < v.size(); i++) { res = std::min(res, v[i] - v[i - 1]); } return res; };
    const auto four = mtmd_layers_fixed(layers, some, 4), two = mtmd_layers_fixed(layers, some, 2), ten = mtmd_layers_fixed(layers, some, 10);
    t.assert_true("4 stay: nothing is read in the steps", four.size() == 4 && left(four) == 1);
    t.assert_true("2 stay: 3 take turns", two.size() == 2 && left(two) == 3);
    t.assert_true("10 stay: 4 of those and 6 others, each once", ten.size() == 10 && left(ten) == 1 && apart_by(ten) > 0);
    t.assert_true("all fit in RAM: any", mtmd_layers_fixed(layers, {}, 3).size() == 3 && apart_by(mtmd_layers_fixed(layers, {}, 3)) >= 10);
    t.assert_true("room for every layer", mtmd_layers_fixed(layers, some, 40) == layers);
    t.assert_true("none stays", mtmd_layers_fixed(layers, some, 0).empty());

    // how many layers load ahead. All alike: sending hides behind computing with one ahead, or never
    const std::vector<mtmd_layer_cost> alike(36, { 0.15, 0.0, 0.25 }), slow(36, { 0.3, 0.0, 0.25 });
    auto alike_to = [](double a, double b) { return std::abs(a - b) < 1e-6; };
    t.assert_true("one place: nothing hides", alike_to(mtmd_step_seconds(alike, 1), 36 * 0.4));
    t.assert_true("one ahead: computing alone", alike_to(mtmd_step_seconds(alike, 2), 36 * 0.25) && alike_to(mtmd_step_seconds(alike, 4), 36 * 0.25));
    t.assert_true("the link is slower: it decides, however many are ahead", alike_to(mtmd_step_seconds(slow, 2), 36 * 0.3) && alike_to(mtmd_step_seconds(slow, 4), 36 * 0.3));
    std::vector<mtmd_layer_cost> uneven; // a short one behind each long one: one ahead waits, two ahead do not
    for (int i = 0; i < 18; i++) { uneven.push_back({ 0.2, 0.0, 0.35 }); uneven.push_back({ 0.2, 0.0, 0.1 }); }
    t.assert_true("uneven layers: more ahead helps", mtmd_step_seconds(uneven, 2) > 1.1 * 18 * 0.45 && alike_to(mtmd_step_seconds(uneven, 3), 18 * 0.45));
    t.assert_equal("even layers: two places, the others keep layers", 2, (int) mtmd_land_places(layers, some, 4, { 0.15, 2.2, 0.25 }));
    // 6 places, the link is slower: while a layer that stays computes, sending goes on only with two ahead. 33 layers are sent in 9.9 s then and nothing waits; one ahead takes 10.2 s, three ahead send
    // a layer more, 10.2 s too
    t.assert_equal("the link is slower: two ahead", 3, (int) mtmd_land_places(layers, {}, 6, { 0.3, 0.0, 0.25 }));
    t.assert_equal("one place in all", 1, (int) mtmd_land_places(layers, {}, 1, { 0.3, 0.0, 0.25 }));
}

// The published formulas of MAGI 2, one row and one value after the other. All matrices lie as [outputs][inputs]
struct plain_magi {
    using rows_t = std::vector<std::vector<double>>;
    const std::map<std::string, ggml_tensor *> & weights;
    std::array<int, 3> n_of;
    int kind_of(size_t row) const { return row < (size_t) n_of[0] ? 0 : row < (size_t) n_of[0] + n_of[1] ? 1 : 2; }
    const ggml_tensor * find(const std::string & name, const char * end, size_t row) const {
        const auto it = weights.find("v.gen.dit." + name + end);
        return it != weights.end() ? it->second : weights.at("v.gen.dit." + name + "." + std::to_string(kind_of(row)) + end);
    }
    static double at(const ggml_tensor * x, int64_t i) { return ((const float *) x->data)[i]; }
    static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
    static std::vector<double> times(const ggml_tensor * w, const double * x, int64_t matrix = 0) {
        std::vector<double> y(w->ne[1], 0.0);
        for (int64_t o = 0; o < w->ne[1]; o++) { for (int64_t i = 0; i < w->ne[0]; i++) { y[o] += at(w, (matrix * w->ne[1] + o) * w->ne[0] + i) * x[i]; } }
        return y;
    }
    std::vector<double> linear(const std::string & name, const std::vector<double> & x, size_t row) const { return times(find(name, ".weight", row), x.data()); }
    static void norm(double * x, int64_t n, const ggml_tensor * w) {
        double sum = 0.0;
        for (int64_t i = 0; i < n; i++) { sum += x[i] * x[i]; }
        for (int64_t i = 0; i < n; i++) { x[i] *= (w ? at(w, i) : 1.0) / std::sqrt(sum / n + 1e-6); }
    }
    static std::vector<double> gated(const std::vector<double> & x) {
        const size_t n = x.size() / 2;
        std::vector<double> y(n);
        for (size_t i = 0; i < n; i++) {
            const double g = std::min(x[i], 7.0), u = std::clamp(x[n + i], -7.0, 7.0);
            y[i] = g * sigmoid(1.702 * g) * (u + 1.0);
        }
        return y;
    }
    rows_t attention(const std::string & name, rows_t x, const mtmd_graph_magi::places_t & places) const {
        const size_t n = x.size(), d = 128;
        const ggml_tensor * sinks = weights.at("v.gen.dit." + name + ".sinks");
        const size_t n_q = sinks->ne[0];
        rows_t q, k, v, open, res;
        for (size_t r = 0; r < n; r++) {
            norm(x[r].data(), x[r].size(), find(name + ".pre_norm", ".weight", r));
            open.push_back(linear(name + ".linear_g", x[r], r));
            const auto qkv = linear(name + ".linear_qkv", x[r], r);
            const size_t n_kv = (qkv.size() / d - n_q) / 2;
            q.emplace_back(qkv.begin(), qkv.begin() + n_q * d);
            k.emplace_back(qkv.begin() + n_q * d, qkv.begin() + (n_q + n_kv) * d);
            v.emplace_back(qkv.begin() + (n_q + n_kv) * d, qkv.end());
            auto turn = [&](std::vector<double> & y, const char * of) {
                for (size_t h = 0; h < y.size() / d; h++) {
                    double * p = &y[h * d];
                    norm(p, d, find(name + of, ".weight", r));
                    static constexpr size_t half = 6144 / 64 / 2; // the last 32 values of a head keep their direction
                    for (size_t i = 0; i < half; i++) {
                        const double c = places.cos[r * half + i], s = places.sin[r * half + i], a = p[i], b = p[i + half];
                        p[i] = a * c - b * s; p[i + half] = b * c + a * s;
                    }
                }
            };
            turn(q[r], ".q_norm"); turn(k[r], ".k_norm");
        }
        const size_t each = n_q / (k[0].size() / d);
        for (size_t r = 0; r < n; r++) {
            std::vector<double> out(n_q * d, 0.0);
            for (size_t h = 0; h < n_q; h++) {
                std::vector<double> w(n);
                double sum = std::exp(at(sinks, h)); // the key without a value
                for (size_t o = 0; o < n; o++) {
                    double dot = 0.0;
                    for (size_t i = 0; i < d; i++) { dot += q[r][h * d + i] * k[o][h / each * d + i]; }
                    sum += w[o] = std::exp(dot / std::sqrt((double) d));
                }
                for (size_t o = 0; o < n; o++) { for (size_t i = 0; i < d; i++) { out[h * d + i] += w[o] / sum * v[o][h / each * d + i] * sigmoid(open[r][h]); } }
            }
            res.push_back(linear(name + ".linear_proj", out, r));
        }
        return res;
    }
    std::vector<double> mlp(const std::string & name, std::vector<double> x, size_t r) const {
        norm(x.data(), x.size(), find(name + ".pre_norm", ".weight", r));
        if (!weights.count("v.gen.dit." + name + ".split_linear.weight")) { return linear(name + ".down_proj", gated(linear(name + ".gate_up_proj", x, r)), r); }
        const auto in = linear(name + ".split_linear", x, r);
        std::vector<double> all(in.size(), 0.0);
        for (int h = 0; weights.count("v.gen.dit." + name + ".moe_mlp." + std::to_string(h) + ".router.weight"); h++) {
            const std::string head = "v.gen.dit." + name + ".moe_mlp." + std::to_string(h) + ".";
            const ggml_tensor * router = weights.at(head + "router.weight"), * bias = weights.at(head + "router.expert_bias");
            const size_t width = router->ne[0];
            auto score = times(router, &in[h * width]);
            for (double & s : score) { s = sigmoid(s); }
            std::vector<int> order(score.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return score[a] + at(bias, a) > score[b] + at(bias, b); });
            order.resize(8);
            double sum = 0.0;
            for (int e : order) { sum += score[e]; }
            for (int e : order) {
                auto y = times(weights.at(head + "W_gate_up.weight"), &in[h * width], e);
                for (double & a : y) { a *= at(weights.at(head + "W_gate_up.scale"), e); }
                y = times(weights.at(head + "W_down.weight"), gated(y).data(), e);
                for (size_t i = 0; i < width; i++) { all[h * width + i] += 5.16 * score[e] / sum * at(weights.at(head + "W_down.scale"), e) * y[i]; }
            }
        }
        auto res = linear(name + ".merge_linear", all, r);
        for (const char * of : { ".shared", ".modality" }) {
            const auto y = linear(name + of + "_down_proj", gated(linear(name + of + "_gate_up_proj", x, r)), r);
            for (size_t i = 0; i < y.size(); i++) { res[i] += y[i]; }
        }
        return res;
    }
    void mixed(const std::string & name, rows_t & x, const std::function<rows_t(const rows_t &)> & f) const {
        const int S = 4;
        const size_t d = x[0].size() / S;
        rows_t in, back, m;
        for (size_t r = 0; r < x.size(); r++) {
            auto all = x[r];
            norm(all.data(), all.size(), nullptr);
            auto h = linear(name + ".proj", all, r);
            for (size_t i = 0; i < h.size(); i++) { h[i] += at(weights.at("v.gen.dit." + name + ".bias"), i); }
            in.emplace_back(d, 0.0);
            for (int j = 0; j < S; j++) { for (size_t i = 0; i < d; i++) { in[r][i] += sigmoid(h[j]) * x[r][j * d + i]; } }
            back.push_back({ 2 * sigmoid(h[4]), 2 * sigmoid(h[5]), 2 * sigmoid(h[6]), 2 * sigmoid(h[7]) });
            std::vector<double> p(h.begin() + 2 * S, h.end());
            for (double & a : p) { a = std::exp(a); }
            auto even = [&](int step, int next) {
                for (int a = 0; a < S; a++) {
                    double sum = 0.0;
                    for (int b = 0; b < S; b++) { sum += p[a * next + b * step]; }
                    for (int b = 0; b < S; b++) { p[a * next + b * step] /= sum; }
                }
            };
            even(1, S);
            for (int i = 0; i < 20; i++) { even(S, 1); even(1, S); }
            m.push_back(p);
        }
        const auto added = f(in);
        for (size_t r = 0; r < x.size(); r++) {
            const auto old = x[r];
            for (int i = 0; i < S; i++) {
                for (size_t c = 0; c < d; c++) {
                    double y = back[r][i] * added[r][c];
                    for (int j = 0; j < S; j++) { y += m[r][i * S + j] * old[j * d + c]; }
                    x[r][i * d + c] = y;
                }
            }
        }
    }
};

static void test_magi(testing & t) {
    using magi = mtmd_graph_magi;
    t.assert_equal("latent frames of 61", 16, magi::latent_frames(61));
    t.assert_equal("rows of sound beside 16 latent frames, 4.88 s", 211, magi::sound_rows(16));
    t.assert_true("noise level of the sound at the middle step", std::fabs(magi::level_shifted(7.0f * 0.5f / 4.0f, 7.0f, 3.0f) - 0.75f) < 1e-6f && magi::level_shifted(1.0f, 7.0f, 3.0f) == 1.0f && magi::level_shifted(0.0f, 7.0f, 3.0f) == 0.0f);

    const int n_clip = 8, n_sound = 3, n_text = 4, n = n_clip + n_sound + n_text, d = 128, n_q = 4; // rows; width; heads that ask
    const auto places = magi::places(2, 2, 2, n_sound, n_text);
    t.assert_true("one place a row", places.cos.size() == (size_t) n * 48 && places.sin.size() == places.cos.size());
    // seconds = max(5 / 12.5, 3 * 1024 / 44100) = 0.4: the second latent frame is the time from 0.08 to 0.4
    t.assert_true("time of the second latent frame", std::fabs(places.sin[4 * 48 + 12] - std::sin(0.24 * 5.0)) < 1e-5);
    t.assert_true("rows and columns lie around the middle", std::fabs(places.sin[24] - std::sin(-0.5)) < 1e-6 && std::fabs(places.sin[48 + 36] - std::sin(0.5)) < 1e-6);
    t.assert_true("the second row of the text", std::fabs(places.sin[(n_clip + n_sound + 1) * 48] - std::sin(3.0)) < 1e-6 && places.cos[(n_clip + n_sound + 1) * 48 + 12] == 1.0f);

    small_network w(128, 1, 0, false);
    std::mt19937 random(1);
    auto draw = [&]() { return (float) random() / (float) random.max() * 2.0f - 1.0f; };
    auto add = [&](const std::string & name, float scale, float middle, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) {
        w.add("magi", ne0, ne1 * ne2);
        ggml_tensor * x = w.weights["v.gen.dit.magi"];
        w.weights.erase("v.gen.dit.magi");
        for (int64_t i = 0; i < ggml_nelements(x); i++) { ((float *) x->data)[i] = middle + scale * draw(); }
        w.weights["v.gen.dit." + name] = ggml_reshape_3d(w.ctx.get(), x, ne0, ne1, ne2);
    };
    auto matrix = [&](const std::string & name, int n_in, int n_out, bool kinds, float gain = 2.0f) {
        for (int k = 0; k < (kinds ? 3 : 1); k++) { add(name + (kinds ? "." + std::to_string(k) : "") + ".weight", gain / std::sqrt((float) n_in), 0.0f, n_in, n_out); }
    };
    auto norm = [&](const std::string & name, int n, bool kinds) { for (int k = 0; k < (kinds ? 3 : 1); k++) { add(name + (kinds ? "." + std::to_string(k) : "") + ".weight", 0.5f, 1.0f, n); } };
    for (const auto & [name, n_in] : { std::pair<const char *, int>{ "video", magi::n_latent }, { "audio", magi::n_sound_values }, { "text", 96 } }) {
        matrix(std::string("pre_adapter.") + name + "_embedder", n_in, 4 * d, false);
        add(std::string("pre_adapter.") + name + "_embedder.bias", 0.1f, 0.0f, 4 * d);
    }
    matrix("post_adapter.final_linear_video", 4 * d, magi::n_latent, false); matrix("post_adapter.final_linear_audio", 4 * d, magi::n_sound_values, false);
    for (int il = 0; il < 2; il++) {
        const std::string name = "block.layers." + std::to_string(il) + ".";
        const bool kinds = il == 0;
        for (const char * of : { "mhc_attn", "mhc_mlp" }) { matrix(name + of + ".proj", 4 * d, 24, kinds, 3.0f); add(name + of + ".bias", 1.0f, 0.0f, 24); }
        norm(name + "attention.pre_norm", d, kinds); norm(name + "attention.q_norm", 128, kinds); norm(name + "attention.k_norm", 128, kinds);
        add(name + "attention.sinks", 2.0f, 2.0f, n_q);
        matrix(name + "attention.linear_g", d, n_q, kinds); matrix(name + "attention.linear_qkv", d, (n_q + 4) * 128, kinds); matrix(name + "attention.linear_proj", n_q * 128, d, kinds);
        norm(name + "mlp.pre_norm", d, true);
        if (kinds) { matrix(name + "mlp.gate_up_proj", d, 2 * 96, true, 6.0f); matrix(name + "mlp.down_proj", 96, d, true); continue; }
        matrix(name + "mlp.split_linear", d, 2 * 64, false); matrix(name + "mlp.merge_linear", 2 * 64, d, false);
        matrix(name + "mlp.shared_gate_up_proj", d, 2 * 32, false); matrix(name + "mlp.shared_down_proj", 32, d, false);
        matrix(name + "mlp.modality_gate_up_proj", d, 2 * 48, true); matrix(name + "mlp.modality_down_proj", 48, d, true);
        for (int h = 0; h < 2; h++) {
            const std::string head = name + "mlp.moe_mlp." + std::to_string(h) + ".";
            matrix(head + "router", 64, 20, false); add(head + "router.expert_bias", 0.3f, 0.0f, 20);
            add(head + "W_gate_up.weight", 0.25f, 0.0f, 64, 2 * 40, 20); add(head + "W_gate_up.scale", 0.3f, 1.0f, 20);
            add(head + "W_down.weight", 0.25f, 0.0f, 40, 64, 20);        add(head + "W_down.scale", 0.3f, 1.0f, 20);
        }
    }
    std::vector<float> clip(magi::n_latent * n_clip), sound(magi::n_sound_values * n_sound), text(96 * n_text);
    for (auto * x : { &clip, &sound, &text }) { for (float & v : *x) { v = draw(); } }
    const auto time = magi::waves({ 0.8f, 0.6f, 0.0f });
    t.assert_true("waves of the noise levels", time.size() == 3 * 64 && std::fabs(time[1] - std::cos(800.0f * 0.7498942f)) < 1e-3f && time[2 * 64] == 1.0f && time[2 * 64 + 32] == 0.0f);

    plain_magi::rows_t x;
    const plain_magi plain { w.weights, { n_clip, n_sound, n_text } };
    for (int r = 0; r < n; r++) {
        const int kind = plain.kind_of(r), first = kind == 0 ? 0 : kind == 1 ? n_clip : n_clip + n_sound;
        const std::string name = std::string("v.gen.dit.pre_adapter.") + (kind == 0 ? "video" : kind == 1 ? "audio" : "text") + "_embedder";
        const auto & from = kind == 0 ? clip : kind == 1 ? sound : text;
        const size_t width = w.weights.at(name + ".weight")->ne[0];
        const std::vector<double> in(from.begin() + (r - first) * width, from.begin() + (r - first + 1) * width);
        x.push_back(plain_magi::times(w.weights.at(name + ".weight"), in.data()));
        for (size_t i = 0; i < x[r].size(); i++) { x[r][i] = i < 64 ? time[kind * 64 + i] : x[r][i] + plain_magi::at(w.weights.at(name + ".bias"), i); }
    }
    for (int il = 0; il < 2; il++) {
        const std::string name = "block.layers." + std::to_string(il) + ".";
        plain.mixed(name + "mhc_attn", x, [&](const auto & y) { return plain.attention(name + "attention", y, places); });
        plain.mixed(name + "mhc_mlp",  x, [&](const auto & y) { auto z = y; for (size_t r = 0; r < y.size(); r++) { z[r] = plain.mlp(name + "mlp", y[r], r); } return z; });
    }
    std::vector<double> right;
    for (int r = n_clip; r < n_clip + n_sound; r++) { plain_magi::norm(x[r].data(), x[r].size(), nullptr); const auto y = plain.linear("post_adapter.final_linear_audio", x[r], r); right.insert(right.end(), y.begin(), y.end()); }
    for (int r = 0; r < n_clip; r++)                { plain_magi::norm(x[r].data(), x[r].size(), nullptr); const auto y = plain.linear("post_adapter.final_linear_video", x[r], r); right.insert(right.end(), y.begin(), y.end()); }

    mtmd_model model;
    model.hparams.n_layer = 2;
    model.hparams.n_embd  = d;
    magi g(model, w.weights);
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_cgraph * gf = g.build_velocity(n_clip, n_sound, n_text);
    ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
    ggml_gallocr_alloc_graph(alloc.get(), gf);
    for (const auto & [name, values] : { std::pair<const char *, const std::vector<float> *>{ "inp_latent", &clip }, { "inp_sound", &sound }, { "inp_text", &text }, { "inp_time", &time }, { "inp_cos", &places.cos }, { "inp_sin", &places.sin } }) {
        ggml_tensor * in = ggml_graph_get_tensor(gf, name);
        t.assert_equal(std::string("size of ") + name, ggml_nbytes(in), values->size() * sizeof(float));
        std::memcpy(in->data, values->data(), ggml_nbytes(in));
    }
    ggml_backend_graph_compute(backend.get(), gf);
    ggml_tensor * out = ggml_graph_get_tensor(gf, "out");
    t.assert_equal("values of the sound and the clip", right.size(), (size_t) ggml_nelements(out));
    double loud = 0.0, off = 0.0;
    for (size_t i = 0; i < right.size(); i++) { loud += right[i] * right[i]; off += std::pow(right[i] - ((float *) out->data)[i], 2); }
    magi parts[2] = { magi(model, w.weights), magi(model, w.weights) };
    std::vector<float> rows; // between them
    for (int i = 0; i < 2; i++) {
        parts[i].from = i;
        parts[i].to   = i + 1;
        ggml_cgraph * part = parts[i].build_velocity(n_clip, n_sound, n_text);
        ggml_gallocr_ptr place(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        ggml_gallocr_alloc_graph(place.get(), part);
        for (const auto & [name, values] : { std::pair<const char *, const std::vector<float> *>{ "inp_latent", &clip }, { "inp_sound", &sound }, { "inp_text", &text }, { "inp_time", &time }, { "inp_cos", &places.cos }, { "inp_sin", &places.sin }, { "inp_rows", &rows } }) {
            ggml_tensor * in = ggml_graph_get_tensor(part, name);
            if (in) { std::memcpy(in->data, values->data(), ggml_nbytes(in)); }
        }
        ggml_backend_graph_compute(backend.get(), part);
        ggml_tensor * of = ggml_graph_get_tensor(part, "out");
        rows.assign((float *) of->data, (float *) of->data + ggml_nelements(of));
    }
    t.assert_true("one layer after the other gives the same", rows.size() == right.size() && std::memcmp(rows.data(), out->data, rows.size() * sizeof(float)) == 0);
    // Two cards share the second layer, as one between others: the same rows whatever the border is, also when each keeps its own rows. No card asks for the experts of the other one
    model.hparams.n_layer = 3;
    std::vector<float> before((size_t) 4 * d * n), alone;
    for (float & v : before) { v = draw(); }
    for (int border : { 0, 5, 9, 13 }) {
        for (const bool keeps : { false, true }) {
            if (border == 0 && keeps) { continue; }
            std::vector<mtmd_gen_image_weights> own(2, w.weights);
            for (int card = 0; card < 2; card++) {
                const std::string other = "v.gen.dit.block.layers.1.mlp.moe_mlp." + std::to_string(1 - card) + ".";
                for (auto it = own[card].begin(); it != own[card].end();) { it = it->first.rfind(other, 0) == 0 ? own[card].erase(it) : std::next(it); }
            }
            magi both(model, w.weights);
            both.from = 1;
            both.to   = 2;
            ggml_context_ptr kept(ggml_init({ (size_t) 16 << 20, nullptr, false }));
            if (border > 0) {
                both.lanes = { { &own[0], border }, { &own[1], n } };
                for (int card = 0; keeps && card < 2; card++) {
                    both.here.push_back(ggml_new_tensor_2d(kept.get(), GGML_TYPE_F32, 4 * d, card == 0 ? border : n - border));
                    std::memcpy(both.here[card]->data, before.data() + (card == 0 ? 0 : (size_t) 4 * d * border), ggml_nbytes(both.here[card]));
                }
            }
            std::map<const ggml_tensor *, size_t> card_of;
            both.place = [&](size_t card, ggml_tensor * x) { card_of[x] = card; };
            ggml_cgraph * part = both.build_velocity(n_clip, n_sound, n_text);
            // a card sends in the order of its work: no experts of it between the work that gave a value and the first node of another card that reads it. A part cut out of the value counts as the
            // value: the graph can name the cut late too
            int late = 0;
            std::map<const ggml_tensor *, int> at;
            std::set<std::pair<const ggml_tensor *, size_t>> sent;
            for (int i = 0; border > 0 && i < ggml_graph_n_nodes(part); i++) {
                const ggml_tensor * node = ggml_graph_node(part, i);
                at[node] = i;
                for (const ggml_tensor * src : node->src) {
                    if (!src || at.count(src) == 0 || card_of.count(src) == 0 || card_of.count(node) == 0 || card_of[src] == card_of[node] || !sent.insert({ src, card_of[node] }).second) { continue; }
                    const ggml_tensor * value = src;
                    while ((value->op == GGML_OP_CONT || value->op == GGML_OP_VIEW || value->op == GGML_OP_RESHAPE) && at.count(value->src[0]) > 0) { value = value->src[0]; }
                    for (int k = at[value] + 1; k < i; k++) {
                        const ggml_tensor * between = ggml_graph_node(part, k);
                        late += between->op == GGML_OP_MUL_MAT_ID && card_of.count(between) > 0 && card_of[between] == card_of[src];
                    }
                }
            }
            if (border > 0) { t.assert_true("a card sends before its next experts, border at row " + std::to_string(border), !sent.empty() && late == 0); }
            ggml_gallocr_ptr place(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
            ggml_gallocr_alloc_graph(place.get(), part);
            for (const auto & [name, values] : { std::pair<const char *, const std::vector<float> *>{ "inp_rows", &before }, { "inp_cos", &places.cos }, { "inp_sin", &places.sin } }) {
                if (ggml_tensor * in = ggml_graph_get_tensor(part, name)) { std::memcpy(in->data, values->data(), ggml_nbytes(in)); }
            }
            ggml_backend_graph_compute(backend.get(), part);
            std::vector<float> res;
            if (keeps) {
                for (ggml_tensor * x : both.here) { res.insert(res.end(), (float *) x->data, (float *) x->data + ggml_nelements(x)); }
            } else {
                ggml_tensor * x = ggml_graph_get_tensor(part, "out");
                res.assign((float *) x->data, (float *) x->data + ggml_nelements(x));
            }
            if (border == 0) { alone = res; continue; }
            double all = 0.0, diff = 0.0;
            for (size_t i = 0; i < alone.size(); i++) { all += alone[i] * alone[i]; diff += std::pow(alone[i] - res[i], 2); }
            t.assert_true("two cards, border at row " + std::to_string(border) + (keeps ? ", rows stay" : ""), res.size() == alone.size() && all > 0.0 && std::sqrt(diff / all) < 1e-5);
        }
    }
    t.assert_true("16 heads over 2 and 3 cards", magi::first_head(1, 2, 16) == 8 && magi::first_head(1, 3, 16) == 5 && magi::first_head(3, 3, 16) == 16);
    printf("MAGI 2: difference from the plain formulas %.2e of the values\n", std::sqrt(off / loud));
    t.assert_true("the graph computes the published formulas", loud > 0.0 && std::sqrt(off / loud) < 2e-3); // the keys and values of the attention are in half precision
}

// its five files, two of which are no weights to a text model
static void test_separate_files_stable_audio(testing & t) {
    const std::string dir = "test-gen-image-sa-", net = dir + "net.gguf", text = dir + "text.gguf", rest = dir + "rest.gguf", words = dir + "words.gguf", sound = dir + "sound.gguf";
    auto write = [&](const std::string & path, const char * arch, const std::vector<small_tensor> & tensors, const char * key, uint32_t value) {
        bool ok = write_gguf(path, arch, tensors, 1.0f);
        ggml_context * meta = nullptr;
        gguf_context_ptr old(gguf_init_from_file(path.c_str(), { false, &meta })), g(gguf_init_empty());
        ggml_context_ptr keep(meta);
        gguf_set_val_str(g.get(), "general.architecture", arch);
        gguf_set_val_u32(g.get(), key, value);
        for (ggml_tensor * x = ggml_get_first_tensor(meta); x; x = ggml_get_next_tensor(meta, x)) {
            if (gguf_find_tensor(old.get(), x->name) >= 0) { gguf_add_tensor(g.get(), x); }
        }
        ok = ok && gguf_write_to_file(g.get(), (path + ".new").c_str(), false);
        old.reset();
        std::remove(path.c_str());
        t.assert_true("file written", ok && std::rename((path + ".new").c_str(), path.c_str()) == 0);
    };
    const std::vector<small_tensor> layers = {
        { "dit.memory_tokens", { 128, 4 } }, { "dit.0.ff.out.weight", { 96, 128 } }, { "dit.0.self.q_norm.gamma", { 64 } }, { "dit.cond_embed.0.weight", { 40, 128 } }, { "dit.0.local.0.weight", { 257, 128 } },
        { "dit.0.local.0.bias", { 128 } },
    };
    write(net, "sa3-dit", layers, "dit.differential", 1);
    write(sound, "sa3-ae", { { "ae.running_std", { 1 } }, { "ae.in_proj.bias", { 8 } }, { "ae.enc.x", { 8 } }, { "ae.dec.0.rope.inv_freq", { 16 } } }, "sa3.ae.chunk", 0);
    t.assert_true("files written", write_gguf(text, "sa3-t5gemma", { { "te.embed.weight", { 40, 8 } } }, 1.0f) && write_gguf(rest, "sa3-conditioner", { { "te.padding_embedding", { 40 } }, { "te.secs.weight", { 256, 40 } } }, 1.0f));
    write(words, "sa3-tokenizer", {}, "tok.bos_id", 2);
    const std::string list = net + "," + sound + "," + rest + "," + text + "," + words;
    const auto given = mtmd_models_sort(list);
    t.assert_true("all of its files go to the music model", given.text.empty() && given.own_text && given.media == list);
    try {
        const auto parts = mtmd_parts_open(list);
        auto key = [&](const char * name) { return gguf_find_key(parts.gguf.get(), name); };
        t.assert_equal("width of the text", 40u, gguf_get_val_u32(parts.gguf.get(), key("clip.gen.image.projection_dim")));
        t.assert_equal("each step takes new noise", std::string("lcm"), std::string(gguf_get_val_str(parts.gguf.get(), key("clip.gen.image.sampling.sampler"))));
        t.assert_equal("the tokenizer is found", words, parts.tokenizer_file);
        auto there = [&](const char * name) { return ggml_get_tensor(parts.meta.get(), name) != nullptr; };
        t.assert_true("each part has its weights", there("v.gen.dit.memory_tokens") && there("v.gen.dit.secs.weight") && there("v.gen.dit.0.local.0.bias") && there("v.gen.text.embed.weight") && there("v.gen.text.padding_embedding") && there("v.gen.sound.in_proj.bias"));
        t.assert_true("what is not read stays out", !there("v.gen.dit.0.local.0.weight") && !there("v.gen.sound.enc.x") && !there("v.gen.sound.dec.0.rope.inv_freq"));
    } catch (const std::exception & e) {
        t.assert_true(e.what(), false);
    }
    t.assert_true("without its tokenizer it is refused", parts_refused(net + "," + sound + "," + rest + "," + text));
    write(net, "sa3-dit", layers, "dit.differential", 0);
    t.assert_true("a small one is refused", parts_refused(list));
    for (const auto & path : { net, text, rest, words, sound }) { std::remove(path.c_str()); }
}

// the sound decoder of MiniMax H3 with few channels
static void test_h3_sound(testing & t) {
    small_sound w;
    w.add("latents_mean", 32); w.add("latents_std", 32); w.add("up", 7, 2); w.add("down", 12);
    w.conv("dec_in_proj", 1, 32, 64);
    w.voice("decoder.", 64, 256, { 9, 9, 4, 4, 4, 4, 4 }, 1);
    mtmd_graph_h3_sound g(w.weights);
    const auto sound = w.compute(g, [&] { return g.build(6); }, 0, 1, {});
    t.assert_equal("values", (size_t) 800 * 6, sound.size());
    t.assert_true("they are numbers", std::all_of(sound.begin(), sound.end(), [](float v) { return std::isfinite(v) && std::fabs(v) <= 1.0f; }));
}

// its picture decoder: the pixels of a cell lie where the cell lies
static void test_h3_pictures(testing & t) {
    small_network w(128, 2, 0, false);
    auto add = [&](const std::string & name, int64_t ne0, int64_t ne1 = 1, float scale = 1.0f) {
        w.add("vae", ne0, ne1);
        ggml_tensor * x = w.weights["v.gen.dit.vae"];
        w.weights.erase("v.gen.dit.vae");
        w.weights["v.gen.vae." + name] = x;
        for (int64_t i = 0; i < ggml_nelements(x); i++) { ((float *) x->data)[i] *= scale; }
    };
    auto linear = [&](const std::string & name, int n_in, int n_out) { add(name + ".weight", n_in, n_out); add(name + ".bias", n_out); };
    add("latent_mean", 24); add("latent_std", 24);
    linear("post_quant_conv", 24, 24);
    linear("decoder.x_embedder", 24, 128);
    add("decoder.register_tokens", 128, 4);
    for (int i = 0; i < 2; i++) {
        const std::string name = "decoder.transformer_blocks." + std::to_string(i);
        linear(name + ".attn.to_qkv", 128, 384); linear(name + ".attn.to_out", 128, 128); linear(name + ".ff.w1", 128, 512); linear(name + ".ff.w2", 256, 128);
        add(name + ".norm1.weight", 128); add(name + ".norm2.weight", 128); add(name + ".scale1", 128, 1, 0.0f); add(name + ".scale2", 128, 1, 0.0f); // no cell sees another one
    }
    add("decoder.norm_out.weight", 128); add("decoder.norm_out.bias", 128);
    linear("decoder.proj_out", 128, 3 * 4 * 256);
    // the values of a cell come from the same bias alone: colors behind each other, 4 frames of each, 16 rows of 16 pixels
    ggml_tensor * m = w.weights["v.gen.vae.decoder.proj_out.weight"], * b = w.weights["v.gen.vae.decoder.proj_out.bias"];
    std::fill_n((float *) m->data, ggml_nelements(m), 0.0f);
    for (int i = 0; i < 3 * 4 * 256; i++) { ((float *) b->data)[i] = (i % 256) / 256.0f - 0.5f + 0.1f * (i / 256 % 4) + 0.2f * (i / 1024); }
    mtmd_graph_h3_vae g(w.weights);
    const auto out = w.compute(g, [&] { return g.build_decode(48, 32, 7, true); }, 0, 1, {});
    t.assert_equal("values", (size_t) 48 * 32 * 3 * 28, out.size());
    const float mean[3] = { 0.485f, 0.456f, 0.406f }, dev[3] = { 0.229f, 0.224f, 0.225f };
    int n_wrong = 0;
    for (int f = 0; f < 28; f++) { for (int c = 0; c < 3; c++) { for (int y = 0; y < 32; y++) { for (int x = 0; x < 48; x++) {
        const float v = ((y % 16) * 16 + x % 16) / 256.0f - 0.5f + 0.1f * (f % 4) + 0.2f * c, want = 2 * std::min(std::max(v * dev[c] + mean[c], 0.0f), 1.0f) - 1;
        n_wrong += !(std::fabs(out[((f * 3 + c) * 32 + y) * 48 + x] - want) < 1e-4f);
    } } } }
    t.assert_equal("pixels in a wrong place", 0, n_wrong);
}

static void test_h3_network_in_pieces(testing & t) {
    small_h3 w(192, 2, 96, 3, 7, 4, 6, 12, false); // 29 rows
    const auto first = w.run(1);
    t.assert_equal("values: all rows behind the text", (size_t) 96 * (4 + 6 + 12), first.size());
    t.assert_true("they are numbers", std::all_of(first.begin(), first.end(), [](float v) { return std::isfinite(v); }));
    bool still = true, alive = false;
    for (int i = 0; i < 6; i++) {
        for (int k = 0; k < 96; k++) { (k < 32 ? alive : still) = k < 32 ? alive || first[(4 + i) * 96 + k] != 0.0f : still && first[(4 + i) * 96 + k] == 0.0f; }
    }
    t.assert_true("a row of sound has 32 values and zeros behind them", alive && still);
    for (int n : { 2, 4, 16 }) {
        w.same(t, "in " + std::to_string(n) + " pieces", first, w.run(n));
    }
    for (const auto & borders : std::vector<std::vector<int>>{ { 15, 29 }, { 5, 29 }, { 9, 29 }, { 13, 29 }, { 24, 29 }, { 6, 14, 29 } }) {
        for (int n : { 1, 3 }) {
            w.same(t, std::to_string(borders.size()) + " GPUs, the first one up to row " + std::to_string(borders[0]) + ", " + std::to_string(n) + " pieces", first, w.run(n, 0, 1, borders));
        }
    }
    mtmd_graph_h3 text(w.model, w.weights);
    auto run_text = [&] { return w.compute(text, [&] { return text.build_text(5); }, 0, 1, {}); };
    const auto rows = run_text();
    t.assert_equal("values of the text part", (size_t) 192 * 5, rows.size());

    // what is added to the rows grows with the layers, past the largest value of half precision: no such product is summed in it
    const auto weight_named = [&](const ggml_tensor * x) { for (const auto & [name, one] : w.weights) { if (one == x) { return name; } } return std::string(); };
    const auto wide = [&](ggml_cgraph * gf) {
        int n = 0, narrow = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            const ggml_tensor * one = ggml_graph_node(gf, i);
            const std::string name = one->op == GGML_OP_MUL_MAT ? weight_named(one->src[0]) : "";
            if (name.find(".mlp.fc2.") == std::string::npos && name.find(".attn.out_proj.") == std::string::npos && name.find("condition_proj") == std::string::npos) { continue; }
            n++;
            narrow += ggml_prec_get_acc(one) != GGML_PREC_F32;
        }
        t.assert_true("such products are there", n > 0);
        t.assert_equal("those summed in half precision", 0, narrow);
    };
    text.place = nullptr; // it named something of compute()
    wide(text.build_text(5));

    // some values that attention reads are larger than half precision holds. Larger ones and as much smaller weights behind them give the same rows
    for (const std::string name : { "v.gen.dit.blocks.0.attn.", "v.gen.dit.token_refiner.blocks.0.attn." }) {
        const std::string there = w.weights.count(name + "qkv_proj.weight") > 0 ? name : std::string(name).replace(name.find("dit."), 4, "text.");
        ggml_tensor * qkv = w.weights.at(there + "qkv_proj.weight"), * out = w.weights.at(there + "out_proj.weight");
        const int64_t n = ggml_nelements(qkv);
        for (int64_t i = n / 3 * 2; i < n; i++) { ((float *) qkv->data)[i] *= 1e6f; }
        for (int64_t i = 0; i < ggml_nelements(out); i++) { ((float *) out->data)[i] *= 1e-6f; }
    }
    w.same(t, "with values beyond half precision", first, w.run(1));
    w.same(t, "the text part with such values", rows, run_text());
}

static void test_krea_network_in_pieces(testing & t) {
    small_krea w(512, 1, 96, 3, 12, 20, false);
    const auto first = w.run(1), second = w.run(1, 1, 2);
    t.assert_equal("values: the picture alone", (size_t) 16 * 20, first.size());
    t.assert_true("the passes differ", first != second);
    for (int n : { 2, 4, 16 }) {
        w.same(t, "in " + std::to_string(n) + " pieces", first, w.run(n));
    }
    auto both = first;
    both.insert(both.end(), second.begin(), second.end());
    for (const auto & borders : std::vector<std::vector<int>>{ {}, { 32, 64 }, { 12, 64 }, { 7, 64 }, { 20, 64 }, { 45, 64 }, { 5, 37, 64 }, { 9, 12, 40, 64 } }) {
        for (int n : { 1, 3 }) {
            std::string on;
            for (int b : borders) {
                on += " " + std::to_string(b);
            }
            w.same(t, "two passes, GPUs up to row" + (on.empty() ? " 64" : on) + ", " + std::to_string(n) + " pieces", both, w.run(n, 0, 2, borders));
        }
    }
    for (const auto & borders : std::vector<std::vector<int>>{ { 16, 32 }, { 22, 32 }, { 3, 12, 32 } }) {
        w.same(t, "one pass, " + std::to_string(borders.size()) + " GPUs, the first one up to row " + std::to_string(borders[0]), first, w.run(1, 0, 1, borders));
    }
    // Krea 2, 1024 x 1024 pixels
    small_krea big(6144, 12, 16384, 28, 100, 4096, true);
    double mib[3];
    for (int i = 0; i < 3; i++) {
        mtmd_graph_krea g(big.model, big.weights);
        g.n_chunks = 1 << 2 * i;
        mib[i] = small_network::work_bytes(g.build_velocity(100, 4096)) / 1048576.0;
    }
    t.assert_true("work memory in 1, 4, 16 pieces: " + std::to_string(mib[0]) + ", " + std::to_string(mib[1]) + ", " + std::to_string(mib[2]) + " MiB", mib[1] < 0.8 * mib[0] && mib[2] <= mib[1]);
}

static void test_ideogram_network_in_pieces(testing & t) {
    small_ideogram w(512, 96, 3, 12, 20, false);
    const auto first = w.run(1), second = w.run(1, 1, 2);
    t.assert_equal("values: the picture alone", (size_t) 16 * 20, first.size());
    t.assert_true("the passes differ", first != second);
    for (int n : { 2, 4, 16 }) {
        w.same(t, "in " + std::to_string(n) + " pieces", first, w.run(n));
    }
    auto both = first;
    both.insert(both.end(), second.begin(), second.end());
    for (const auto & borders : std::vector<std::vector<int>>{ {}, { 32, 64 }, { 7, 64 }, { 20, 64 }, { 9, 12, 40, 64 } }) {
        w.same(t, "two passes, " + std::to_string(borders.size()) + " GPUs", both, w.run(3, 0, 2, borders));
    }
    w.n_given = 7; // of the 20 rows: each reads four of the values
    const auto with = w.run(1), with_second = w.run(1, 1, 2);
    t.assert_true("given pictures change it", with != first);
    auto with_both = with;
    with_both.insert(with_both.end(), with_second.begin(), with_second.end());
    w.same(t, "given pictures in 4 pieces", with, w.run(4));
    w.same(t, "given pictures, two passes", with_both, w.run(3, 0, 2));
    w.n_given = 0;
    const auto given = mtmd_gen_image_layout_ideogram(3, std::vector<std::pair<int, int>> { { 4, 6 }, { 2, 2 }, { 2, 4 } });
    t.assert_true("places of given pictures", given.n_given == 7 && given.n_tokens() == 3 + 6 + 1 + 8 && given.pos[0][3] == 3 && given.pos[1][8] == 4 && given.pos[2][8] == 5 && given.pos[0][9] == 7 && given.pos[0][10] == 65536);
    std::vector<float> cells(2 * 4 * 8); // tokens of 2 x 4, each with two values of its four cells
    for (size_t i = 0; i < cells.size(); i++) { cells[i] = (float) i; }
    const auto given_rows = mtmd_gen_image_ideogram_given(cells, 2, 4, 8);
    t.assert_true("values of a given picture", given_rows.size() == cells.size() && given_rows[0] == 0 && given_rows[1] == 4 && given_rows[2] == 1 && given_rows[4] == 8 && given_rows[8] == 2 && given_rows[16] == 32 && given_rows[32] == 16);
    const auto layout = mtmd_gen_image_layout_ideogram(3, std::vector<std::pair<int, int>> { { 2, 4 } });
    t.assert_true("places of the text", layout.pos[0][2] == 2 && layout.pos[1][2] == 2 && layout.pos[2][2] == 2);
    t.assert_true("places of the picture", layout.n_tokens() == 11 && layout.pos[0][10] == 65536 && layout.pos[1][10] == 65537 && layout.pos[2][10] == 65539);
}

static void test_z_image_network_in_pieces(testing & t) {
    small_z_image w(256, 96, 3, 12, 20);
    const auto first = w.run(1), second = w.run(1, 1, 2);
    t.assert_equal("values: the picture alone", (size_t) 16 * 20, first.size());
    t.assert_true("the passes differ", first != second);
    for (int n : { 2, 4, 16 }) {
        w.same(t, "in " + std::to_string(n) + " pieces", first, w.run(n));
    }
    auto both = first;
    both.insert(both.end(), second.begin(), second.end());
    // whole pieces on each GPU: these weights make 0.03 of a change of 1e-7, as pieces with an odd number of rows are rounded in another way
    for (const auto & borders : std::vector<std::vector<int>>{ {}, { 32, 64 }, { 12, 64 }, { 7, 64 }, { 20, 64 }, { 9, 12, 40, 64 } }) {
        w.same(t, "two passes, " + std::to_string(borders.size()) + " GPUs", both, w.run(1, 0, 2, borders));
    }
    // 4128 rows that all ask alike, at 1024 x 1024 pixels, with values of 524 gave no number: 524 * 4128 / 8 is more than half precision holds
    for (int n : { 8, 9, 64, 1056, 4128, 16416 }) {
        const float scale = mtmd_half_sum_scale(n);
        t.assert_true("the sum over " + std::to_string(n) + " rows", scale * n / 8 <= 1.0f && scale * n / 8 > 0.5f);
    }
    const auto layout = mtmd_gen_image_layout_z_image(32, 3, 12); // 36 tokens and 28 rows of padding
    t.assert_true("rows: a multiple of 32 of each kind", layout.n_prefix == 32 && layout.n_tokens() == 96);
    t.assert_true("places of the text", layout.pos[0][0] == 1 && layout.pos[0][31] == 32 && layout.pos[1][31] == 0 && layout.pos[2][31] == 0);
    t.assert_true("places of the picture", layout.pos[0][67] == 33 && layout.pos[1][67] == 2 && layout.pos[2][67] == 11);
    t.assert_true("places of its padding", layout.pos[0][68] == 0 && layout.pos[1][68] == 0 && layout.pos[2][95] == 0);
}

static void test_ming_network_in_pieces(testing & t) {
    small_z_image w(256, 96, 3, 260, 20, true); // the last 4 rows of the text have the width of the network
    const auto first = w.run(1), second = w.run(1, 1, 2);
    for (int n : { 2, 4, 16 }) {
        w.same(t, "in " + std::to_string(n) + " pieces", first, w.run(n));
    }
    auto both = first;
    both.insert(both.end(), second.begin(), second.end());
    for (const auto & borders : std::vector<std::vector<int>>{ {}, { 280, 560 }, { 258, 560 }, { 100, 300, 560 } }) {
        w.same(t, "two passes, " + std::to_string(borders.size()) + " GPUs", both, w.run(1, 0, 2, borders));
    }
    const auto layout = mtmd_gen_image_layout_ming(300, 3, 12);
    t.assert_true("no padding", layout.n_prefix == 300 && layout.n_tokens() == 336);
    t.assert_true("places as if the text had some", layout.pos[0][299] == 300 && layout.pos[0][300] == 321 && layout.pos[0][335] == 321 && layout.pos[1][335] == 2 && layout.pos[2][335] == 11);
}

static void test_ming_text(testing & t) {
    const auto rows = mtmd_gen_image_ming_places({ 7, 8, 9 }); // the start of the picture is row 3, the rows that ask are 4 to 259
    t.assert_true("tokens", rows.tokens.size() == 261 && rows.tokens[3] == 157158 && rows.tokens[4] == 157157 && rows.tokens[259] == 157157 && rows.tokens[260] == 157159);
    auto angle = [&](int row, int j) { return std::atan2(rows.sin[row * 32 + j], rows.cos[row * 32 + j]); };
    auto near_to = [](double a, double b) { return std::fabs(std::remainder(a - b, 2 * 3.14159265358979)) < 1e-4; };
    const double f1 = std::pow(600000.0, -1.0 / 32), f25 = std::pow(600000.0, -25.0 / 32);
    t.assert_true("the place of a word", near_to(angle(2, 0), 2) && near_to(angle(2, 1), 2 * f1));
    t.assert_true("the rows that ask are at one time, each in a column", near_to(angle(4, 0), 4) && near_to(angle(200, 0), 4) && near_to(angle(4, 1), (4 - 127) * f1) && near_to(angle(200, 1), (200 - 127) * f1) && near_to(angle(200, 25), 4 * f25));
    t.assert_true("behind them", near_to(angle(260, 0), 5) && near_to(angle(260, 1), 5 * f1));

    // the group with the single best expert is not among the best groups
    static constexpr int n_each = 32, n_group = 8, n = 2;
    ggml_context_ptr ctx(ggml_init({ (size_t) 1 << 24, nullptr, false }));
    ggml_tensor * asked = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_each * n_group, n);
    float * v = (float *) asked->data;
    for (int i = 0; i < n_each * n_group * n; i++) { v[i] = 0.001f * (i * 37 % 101); }
    for (int row = 0; row < n; row++) {
        float * r = v + row * n_each * n_group;
        r[0 * n_each + 5] = 0.9f; // alone
        for (int g : { 2, 3, 5, 7 - row }) { r[g * n_each + 1] = r[g * n_each + 30] = 0.6f; }
    }
    ggml_tensor * out = mtmd_graph_ming_text::outside_groups(ctx.get(), asked);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_graph_compute(backend.get(), gf);
    bool right = true;
    for (int row = 0; row < n; row++) {
        for (int i = 0; i < n_each * n_group; i++) {
            const int g = i / n_each;
            const float got = ((const float *) out->data)[row * n_each * n_group + i];
            right = right && (g == 2 || g == 3 || g == 5 || g == 7 - row ? got == 0.0f : got < -1e29f);
        }
    }
    t.assert_true("only experts of the best groups", right);
}

// value i of a head turns with the one half a head behind it, not with its neighbour
static void test_moss_image_turns(testing & t) {
    ggml_context_ptr ctx(ggml_init({ (size_t) 16 << 20, nullptr, /*.no_alloc =*/ false }));
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    const int d = 128, n_rows = 3, places[3][n_rows] = { { 4, 6, 6 }, { 0, -1, 31 }, { 0, -4, 5 } }; // in halves
    ggml_tensor * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d, 1, n_rows), * pos[3];
    for (int i = 0; i < d * n_rows; i++) { ((float *) x->data)[i] = std::sin(0.7f * i); }
    for (int i = 0; i < 3; i++) {
        pos[i] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n_rows);
        std::copy(places[i], places[i] + n_rows, (int32_t *) pos[i]->data);
    }
    ggml_tensor * y = mtmd_graph_moss_image::turned_by(ctx.get(), x, pos);
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, y);
    ggml_backend_graph_compute(backend.get(), gf);
    double worst = 0.0;
    for (int r = 0; r < n_rows; r++) {
        const float * in = (const float *) x->data + r * d, * out = (const float *) y->data + r * d;
        for (int i = 0; i < d / 2; i++) {
            const double angle = i < 16 ? 0.0 : 0.5 * places[i / 16 - 1][r] * std::pow(10000.0, -(i % 16) / 16.0), c = std::cos(angle), s = std::sin(angle);
            worst = std::max({ worst, std::fabs(out[i] - (c * in[i] - s * in[i + d / 2])), std::fabs(out[i + d / 2] - (s * in[i] + c * in[i + d / 2])) });
        }
    }
    t.assert_true("as the formula says", worst < 1e-4);
}

static void test_moss_image_network_in_pieces(testing & t) {
    small_moss_image w(256, 96, 24, 12, 20);
    const auto first = w.run(1), second = w.run(1, 1, 2);
    t.assert_equal("values: the picture alone", (size_t) 16 * 20, first.size());
    t.assert_true("the passes differ", first != second);
    t.assert_true("the pass without the prompt leaves a layer out", second != w.run(1, 1, 2, {}, 0));
    for (int n : { 2, 4, 16 }) {
        w.same(t, "in " + std::to_string(n) + " pieces", first, w.run(n));
    }
    auto both = first;
    both.insert(both.end(), second.begin(), second.end());
    for (const auto & borders : std::vector<std::vector<int>>{ {}, { 32, 64 }, { 12, 64 }, { 20, 64 } }) {
        w.same(t, "two passes, " + std::to_string(borders.size()) + " GPUs", both, w.run(1, 0, 2, borders));
    }
    w.n_texts = { 7 };
    w.starts  = { { "inp_text", 8 * 12 }, { "inp_pos_0", 32 }, { "inp_pos_1", 32 }, { "inp_pos_2", 32 } };
    const auto shorter = w.run(1, 1, 2);
    both.resize(first.size());
    both.insert(both.end(), shorter.begin(), shorter.end());
    w.n_texts = { 12, 7 };
    w.starts.clear();
    for (const auto & borders : std::vector<std::vector<int>>{ {}, { 32, 59 }, { 12, 59 }, { 20, 59 }, { 36, 59 } }) {
        w.same(t, "a prompt of 12 rows and one of 7, " + std::to_string(borders.size()) + " GPUs", both, w.run(1, 0, 2, borders));
        w.same(t, "the same in 4 pieces", both, w.run(4, 0, 2, borders));
    }
    const auto layout = mtmd_gen_image_layout_moss_image(3, 2, 5);
    t.assert_true("places of the text", layout.n_prefix == 3 && layout.n_tokens() == 13 && layout.pos[0][2] == 4 && layout.pos[1][2] == 0 && layout.pos[2][2] == 0);
    t.assert_true("places of the picture: around its middle, in halves", layout.pos[0][3] == 6 && layout.pos[1][3] == -1 && layout.pos[2][3] == -4 && layout.pos[0][12] == 6 && layout.pos[1][12] == 1 && layout.pos[2][12] == 4);
}

// the noise levels that the published scheduler gives: a mean of 1.25 at 1024 tokens, a width of 2.25
static void test_ideogram_schedule(testing & t) {
    const auto s = mtmd_gen_image_schedule("logit_normal", 4, mtmd_gen_image_shift_ideogram(1024));
    auto level = [](double z) { return 1.0 / (1.0 + std::exp(-(1.25 + 2.25 * z))); };
    t.assert_true("the first one", std::fabs(s[0] - 1.0) < 1e-6);
    t.assert_true("a quarter, the half, three quarters", std::fabs(s[1] - level(0.6744897502)) < 1e-6 && std::fabs(s[2] - level(0.0)) < 1e-6 && std::fabs(s[3] - level(-0.6744897502)) < 1e-6);
    t.assert_true("four times the tokens", std::fabs(std::log(mtmd_gen_image_shift_ideogram(4096)) - (1.25 + 0.25 * std::log(4.0))) < 1e-5);
}

// Krea 2 as it is published: its network with vectors in half precision, and the VAE of Wan 2.1
static void test_separate_files_krea(testing & t) {
    const std::string vae = "test-mtmd-parts-krea.safetensors";
    const std::vector<small_tensor> tensors = {
        { "first.weight", { 64, 256 } }, { "txtfusion.projector.weight", { 12 } }, { "txtmlp.0.scale", { 8 } }, { "blocks.0.mlp.up.weight", { 256, 96 } },
        { "blocks.0.attn.qknorm.qnorm.scale", { 128 } }, { "blocks.1.mlp.up.weight", { 256, 96 } }, { "last.modulation.lin", { 256, 2 }, GGML_TYPE_F16 },
    };
    for (const bool raw : { false, true }) {
        const std::string net = raw ? "test-mtmd-parts-Krea-2-Raw.gguf" : "test-mtmd-parts-Krea-2-Turbo.gguf";
        t.assert_true("files written", write_gguf(net, "krea2", tensors, 0.0f) && write_safetensors(vae,
            R"({"conv2.weight":{"dtype":"F32","shape":[16,1,1,1,1],"data_offsets":[0,64]}})", std::vector<float>(16, 1.0f)));
        const auto parts = mtmd_parts_open(net + "," + vae);
        gguf_context * g = parts.gguf.get();
        auto setting = [&](const char * key) { return gguf_get_val_u32(g, gguf_find_key(g, key)); };
        t.assert_equal("kind", std::string("krea2"), std::string(gguf_get_val_str(g, gguf_find_key(g, "clip.gen.image.projector_type"))));
        t.assert_equal("layers", 2u, setting("clip.gen.image.block_count"));
        t.assert_equal("heads", 2u, setting("clip.gen.image.attention.head_count"));
        t.assert_equal("width of the prompt's rows: 12 layers", 96u, setting("clip.gen.image.projection_dim"));
        t.assert_equal(raw ? "steps of Raw" : "steps of Turbo", raw ? 28u : 8u, setting("clip.gen.image.sampling.steps"));
        t.assert_equal("only Turbo has a fixed shift", !raw, gguf_find_key(g, "clip.gen.image.sampling.flow_shift") >= 0);
        t.assert_true("vectors arrive in F32", ggml_get_tensor(parts.meta.get(), "v.gen.dit.last.modulation.lin")->type == GGML_TYPE_F32);
        std::remove(net.c_str());
    }
    std::remove(vae.c_str());
}

// the VAE of FLUX.2 with two sizes. Its kernels copy their own cell, its residual blocks and its attention add nothing: what a cell changes most lies where the cell lies
struct small_flux_vae : small_network {
    static constexpr int n_ch = 32, n_latent = 4; // values of a cell; a token has 2 x 2 of them

    void conv(const std::string & name, int k, int n_in, int n_out, float scale = 1.0f) {
        ggml_tensor * w = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, k, k, n_in, n_out), * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_out);
        ggml_set_zero(w);
        ggml_set_zero(b);
        for (int i = 0; i < std::max(n_in, n_out); i++) {
            ((ggml_fp16_t *) w->data)[(size_t) (i % n_out * n_in + i % n_in) * k * k + k * k / 2] = ggml_fp32_to_fp16(scale);
        }
        weights["v.gen.vae." + name + ".weight"] = w;
        weights["v.gen.vae." + name + ".bias"]   = b;
    }
    void vec(const std::string & name, int n, float value, float more) {
        ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
        for (int64_t i = 0; i < n; i++) {
            ((float *) x->data)[i] = value + more * i / n;
        }
        weights["v.gen.vae." + name] = x;
    }
    void norm(const std::string & name) { vec(name + ".weight", n_ch, 1.0f, 0.0f); vec(name + ".bias", n_ch, 0.0f, 0.0f); }
    void resnet(const std::string & name) { norm(name + ".norm1"); norm(name + ".norm2"); conv(name + ".conv1", 3, n_ch, n_ch); conv(name + ".conv2", 3, n_ch, n_ch, 0.0f); }

    small_flux_vae() : small_network(0, 0, 0, false) {
        vec("latent_mean", 4 * n_latent, -0.2f, 0.4f);
        vec("latent_std",  4 * n_latent, 0.7f, 0.9f);
        for (const std::string part : { "encoder", "decoder" }) {
            const bool enc = part == "encoder";
            conv(part + ".conv_in", 3, enc ? 3 : n_latent, n_ch);
            conv(part + ".conv_out", 3, n_ch, enc ? 2 * n_latent : 3);
            norm(part + ".norm_out");
            for (int i = 0; i < 2; i++) {
                for (int k = 0; k < (enc ? 2 : 3); k++) {
                    resnet(part + (enc ? ".down." : ".up.") + std::to_string(i) + ".block." + std::to_string(k));
                }
            }
            resnet(part + ".mid.block_1");
            resnet(part + ".mid.block_2");
            norm(part + ".mid.attn_1.norm");
            for (const char * m : { "q", "k", "v" }) {
                conv(part + ".mid.attn_1." + m, 1, n_ch, n_ch);
            }
            conv(part + ".mid.attn_1.proj_out", 1, n_ch, n_ch, 0.0f);
        }
        conv("encoder.down.0.downsample.conv", 3, n_ch, n_ch);
        conv("decoder.up.1.upsample.conv", 3, n_ch, n_ch);
        conv("encoder.quant_conv", 1, 2 * n_latent, 2 * n_latent);
        conv("decoder.post_quant_conv", 1, n_latent, n_latent);
    }
    std::vector<float> run(bool encode, int width, int height, const std::vector<float> & inp) {
        ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        mtmd_graph_flux_vae g(weights);
        ggml_cgraph * gf = encode ? g.build_encode(width, height, 1, true) : g.build_decode(width, height, 1, true);
        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        ggml_gallocr_alloc_graph(alloc.get(), gf);
        ggml_tensor * t = ggml_graph_get_tensor(gf, encode ? "inp_pixels" : "inp_latent");
        GGML_ASSERT(ggml_nelements(t) == (int64_t) inp.size());
        ggml_backend_tensor_set(t, inp.data(), 0, ggml_nbytes(t));
        ggml_backend_graph_compute(backend.get(), gf);
        t = ggml_graph_get_tensor(gf, "out");
        std::vector<float> res(ggml_nelements(t));
        ggml_backend_tensor_get(t, res.data(), 0, ggml_nbytes(t));
        return res;
    }
};

static void test_flux_vae(testing & t) {
    small_flux_vae vae;
    static constexpr int cols = 11, rows = 9, n_values = 4 * small_flux_vae::n_latent; // of a token
    const mtmd_graph_flux_vae sizes(vae.weights);
    t.assert_equal("values of a token", n_values, sizes.n_channels());
    t.assert_equal("pixels per token", 4, sizes.n_downscale());
    const int w = 4 * cols, h = 4 * rows;
    const auto latent = mtmd_gen_image_philox(1, (size_t) cols * rows * n_values), pixels = mtmd_gen_image_philox(2, (size_t) w * h * 3);
    const auto whole = vae.run(false, w, h, latent), code = vae.run(true, w, h, pixels);
    t.assert_equal("decoded values", pixels.size(), whole.size());
    t.assert_equal("encoded values", latent.size(), code.size());
    for (int cell = 0; cell < 4; cell++) { // of the token in row 2, column 3: left above, right above, left below, right below
        const int x = 2 * 3 + cell % 2, y = 2 * 2 + cell / 2; // counted in cells, each 2 x 2 pixels
        auto most = [](const std::vector<float> & sums) { return (int) (std::max_element(sums.begin(), sums.end()) - sums.begin()); };

        auto other = latent;
        for (int c = 0; c < small_flux_vae::n_latent; c++) {
            other[(size_t) (2 * cols + 3) * n_values + 4 * c + cell] += 3.0f;
        }
        const auto got = vae.run(false, w, h, other);
        std::vector<float> by_cell(2 * cols * 2 * rows);
        for (size_t i = 0; i < got.size(); i++) {
            by_cell[(i / w % h) / 2 * (2 * cols) + i % w / 2] += (got[i] - whole[i]) * (got[i] - whole[i]);
        }
        t.assert_equal("decoder: place of cell " + std::to_string(cell), y * 2 * cols + x, most(by_cell));

        auto painted = pixels;
        for (size_t i = 0; i < painted.size(); i++) {
            painted[i] += (i / w % h) / 2 == (size_t) y && i % w / 2 == (size_t) x ? 3.0f : 0.0f;
        }
        const auto seen = vae.run(true, w, h, painted);
        std::vector<float> by_value(cols * rows * 4);
        for (size_t i = 0; i < seen.size(); i++) {
            by_value[i / n_values * 4 + i % 4] += (seen[i] - code[i]) * (seen[i] - code[i]);
        }
        t.assert_equal("encoder: place of cell " + std::to_string(cell), (2 * cols + 3) * 4 + cell, most(by_value));
    }
}

// values far beyond half precision between two convolutions, which read theirs in it: HAT drew a plain grey picture
static void test_hat_large_values(testing & t) {
    static constexpr int n_embd = 4, n_head = 2, side = 2 * mtmd_graph_hat::window, W = mtmd_graph_hat::window;
    small_network net(0, 0, 0, false);
    auto conv = [&](const std::string & name, int k, int n_in, int n_out, float scale) {
        ggml_tensor * w = ggml_new_tensor_4d(net.ctx.get(), GGML_TYPE_F16, k, k, n_in, n_out), * b = ggml_new_tensor_1d(net.ctx.get(), GGML_TYPE_F32, n_out);
        ggml_set_zero(w);
        ggml_set_zero(b);
        for (int i = 0; i < std::max(n_in, n_out); i++) {
            ((ggml_fp16_t *) w->data)[(size_t) (i % n_out * n_in + i % n_in) * k * k + k * k / 2] = ggml_fp32_to_fp16(scale);
        }
        net.weights[mtmd_tensor_name("v.gen.dit." + name + ".weight")] = w;
        net.weights[mtmd_tensor_name("v.gen.dit." + name + ".bias")]   = b;
    };
    auto both = [&](const std::string & name, int n_in, int n_out = 0) { // a matrix, or a norm
        if (n_out) { net.add(name + ".weight", n_in, n_out); } else { net.add(name + ".weight", n_in); }
        net.add(name + ".bias", n_out ? n_out : n_in);
    };
    net.add("mean", 3);
    conv("conv_first", 3, 3, n_embd, 3e4f);
    both("patch_embed.norm", n_embd);
    const std::string group = "layers.0.", block = group + "residual_group.blocks.0", wide = group + "residual_group.overlap_attn";
    for (const auto & name : { block, wide }) {
        const bool is_wide = name == wide;
        const int across = W + (is_wide ? W * 3 / 2 : W) - 1;
        both(name + ".norm1", n_embd);
        both(name + ".norm2", n_embd);
        both(name + (is_wide ? ".qkv" : ".attn.qkv"), n_embd, 3 * n_embd);
        both(name + (is_wide ? ".proj" : ".attn.proj"), n_embd, n_embd);
        both(name + ".mlp.fc1", n_embd, 2 * n_embd);
        both(name + ".mlp.fc2", 2 * n_embd, n_embd);
        net.add(name + (is_wide ? "" : ".attn") + ".relative_position_bias_table", n_head, across * across);
    }
    conv(block + ".conv_block.cab.0", 3, n_embd, n_embd, 1.0f);
    conv(block + ".conv_block.cab.2", 3, n_embd, n_embd, 1.0f);
    conv(block + ".conv_block.cab.3.attention.1", 1, n_embd, n_embd, 1.0f);
    conv(block + ".conv_block.cab.3.attention.3", 1, n_embd, n_embd, 1.0f);
    conv(group + "conv", 3, n_embd, n_embd, 1.0f);
    both("norm", n_embd);
    conv("conv_after_body", 3, n_embd, n_embd, 1.0f);
    conv("conv_before_upsample.0", 3, n_embd, n_embd, 30.0f); // 9e5 for a white pixel
    conv("upsample.0", 3, n_embd, 4 * n_embd, 1.0f);
    conv("conv_last", 3, n_embd, 3, 1e-6f);

    mtmd_graph_hat g(net.weights);
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_cgraph * gf = g.build(side, side);
    ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
    ggml_gallocr_alloc_graph(alloc.get(), gf);
    auto give = [&](const char * name, const auto & values) {
        ggml_tensor * to = ggml_graph_get_tensor(gf, name);
        if (!to) { return; } // one block: none of the moved windows
        GGML_ASSERT(ggml_nbytes(to) == values.size() * sizeof(values[0]));
        ggml_backend_tensor_set(to, values.data(), 0, ggml_nbytes(to));
    };
    const auto at = mtmd_graph_hat::places_of(side, side);
    std::vector<float> image((size_t) side * side * 3);
    for (size_t i = 0; i < image.size(); i++) { image[i] = i % side < side / 2 ? 0.1f : 1.0f; } // dark on the left, white on the right
    give("inp_image", image);
    give("inp_reads_0", at.reads[0]); give("inp_reads_1", at.reads[1]); give("inp_back_0", at.back[0]); give("inp_back_1", at.back[1]);
    give("inp_reads_wide", at.reads_wide); give("inp_beside", at.beside); give("inp_beside_wide", at.beside_wide); give("inp_mask", at.mask);
    ggml_backend_graph_compute(backend.get(), gf);
    ggml_tensor * out = ggml_graph_get_tensor(gf, "out");
    std::vector<float> got(ggml_nelements(out));
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    t.assert_equal("a picture twice as large", (size_t) 4 * image.size(), got.size());
    t.assert_true("every value is a number", std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }));
    const float dark = got[side * 2 * side + side / 2], white = got[side * 2 * side + side * 3 / 2];
    t.assert_true("white stays lighter than dark: " + std::to_string(white) + ", " + std::to_string(dark), white > dark + 0.1f);
}

// kernels over time lie in the file by frame: what counts or measures them must not ask for the whole one
static void test_seedvr2_vae_sizes(testing & t) {
    small_flux_vae vae;
    mtmd_gen_image_weights by_frame;
    for (const auto & [name, w] : vae.weights) {
        if (w->ne[0] != 3 || w->ne[1] != 3) { by_frame[name] = w; continue; }
        for (const char * k : { ".0", ".1", ".2" }) { by_frame[name + k] = w; }
    }
    const mtmd_graph_seedvr2_vae sizes(by_frame);
    t.assert_equal("pixels per cell", 2, sizes.n_downscale());
}

// Stable Diffusion: a U with two sizes, transformers in both, and the vector of XL
struct small_sd : small_network {
    static constexpr int n_text = 7, n_embd_text = 64, n_vector = 100, w = 6, h = 4; // the vector takes two rows

    void conv(const std::string & name, int k, int n_in, int n_out) {
        ggml_tensor * x = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, k, k, n_in, n_out);
        for (int64_t i = 0; i < ggml_nelements(x); i++) {
            ((ggml_fp16_t *) x->data)[i] = ggml_fp32_to_fp16(0.05f * std::sin(0.7f * i + 1.3f * weights.size()));
        }
        weights["v.gen.dit." + name + ".weight"] = x;
        add(name + ".bias", n_out);
    }
    void linear(const std::string & name, int n_in, int n_out, bool bias = true) {
        add(name + ".weight", n_in, n_out);
        if (bias) {
            add(name + ".bias", n_out);
        }
    }
    void norm(const std::string & name, int n) { add(name + ".weight", n); add(name + ".bias", n); }
    void resnet(const std::string & name, int n_in, int n_out) {
        norm(name + ".in_layers.0", n_in);
        conv(name + ".in_layers.2", 3, n_in, n_out);
        linear(name + ".emb_layers.1", 256, n_out);
        norm(name + ".out_layers.0", n_out);
        conv(name + ".out_layers.3", 3, n_out, n_out);
        if (n_in != n_out) {
            conv(name + ".skip_connection", 1, n_in, n_out);
        }
    }
    void transformer(const std::string & name, int n, int depth) {
        norm(name + ".norm", n);
        linear(name + ".proj_in", n, n);
        linear(name + ".proj_out", n, n);
        for (int i = 0; i < depth; i++) {
            const std::string b = name + ".t." + std::to_string(i);
            for (int k = 1; k <= 3; k++) {
                norm(b + ".norm" + std::to_string(k), n);
            }
            for (int k = 1; k <= 2; k++) {
                const std::string a = b + ".attn" + std::to_string(k);
                linear(a + ".to_q", n, n, false);
                linear(a + ".to_k", k == 1 ? n : n_embd_text, n, false);
                linear(a + ".to_v", k == 1 ? n : n_embd_text, n, false);
                linear(a + ".to_out.0", n, n);
            }
            linear(b + ".ff.net.0.proj", n, 8 * n);
            linear(b + ".ff.net.2", 4 * n, n);
        }
    }
    small_sd() : small_network(64, 1, 4, false) {
        model.hparams.projection_dim = n_embd_text;
        linear("time_embed.0", 64, 256);
        linear("time_embed.2", 256, 256);
        linear("label_emb.0.0", n_vector, 256);
        linear("label_emb.0.2", 256, 256);
        conv("input_blocks.0.0", 3, 4, 64);
        resnet("input_blocks.1.0", 64, 64);
        transformer("input_blocks.1.1", 64, 1);
        conv("input_blocks.2.0.op", 3, 64, 64);
        resnet("input_blocks.3.0", 64, 128);
        transformer("input_blocks.3.1", 128, 2);
        resnet("middle_block.0", 128, 128);
        transformer("middle_block.1", 128, 1);
        resnet("middle_block.2", 128, 128);
        const int from[4] = { 128 + 128, 128 + 64, 128 + 64, 64 + 64 };
        for (int i = 0; i < 4; i++) {
            const std::string name = "output_blocks." + std::to_string(i);
            resnet(name + ".0", from[i], i < 2 ? 128 : 64);
            transformer(name + ".1", i < 2 ? 128 : 64, 1);
        }
        conv("output_blocks.1.2.conv", 3, 128, 128);
        norm("out.0", 64);
        conv("out.2", 3, 64, 4);
    }
    std::vector<float> run(int from, int to, const std::vector<int> & borders = {}) {
        mtmd_graph_sd g(model, weights);
        return compute(g, [&] { return g.build_velocity(n_text, w, h, to - from); }, from, to, borders);
    }
};

static void test_sd_network(testing & t) {
    small_sd net;
    const auto first = net.run(0, 1), second = net.run(1, 2);
    t.assert_equal("values", (size_t) 4 * small_sd::w * small_sd::h, first.size());
    t.assert_true("the passes differ", first != second);
    auto both = first;
    both.insert(both.end(), second.begin(), second.end());
    net.same(t, "two passes in one graph", both, net.run(0, 2));
    net.same(t, "as the planner times it, with one GPU as a lane", both, net.run(0, 2, { small_sd::w * small_sd::h }));
    const int rows = small_sd::n_text + small_sd::w * small_sd::h;
    net.same(t, "each pass on its own GPU", both, net.run(0, 2, { rows, 2 * rows }));
    net.same(t, "a GPU without a pass", both, net.run(0, 2, { 0, 2 * rows }));
    // each part has its say: the prompt, the vector, the connections across the U
    for (const char * name : { "input_blocks.1.1.t.0.attn2.to_v.weight", "label_emb.0.0.weight", "output_blocks.3.0.skip_connection.weight", "output_blocks.1.2.conv.weight" }) {
        ggml_tensor * w = net.weights.at(std::string("v.gen.dit.") + name);
        const std::vector<char> was((char *) w->data, (char *) w->data + ggml_nbytes(w));
        ggml_set_zero(w);
        t.assert_true(std::string("read: ") + name, net.run(0, 1) != first);
        std::memcpy(w->data, was.data(), was.size());
    }
}

static void test_sd_attention(testing & t) { // the widths of a head in the first model, against the formula
    for (const int d : { 40, 80, 160 }) {
        const int n_head = 8, n = d * n_head, n_q = 5, n_passes = 2;
        ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        ggml_context_ptr ctx(ggml_init({ (size_t) 1 << 27, nullptr, false }));
        mtmd_gen_image_weights w;
        for (const char * p : { "to_q", "to_k", "to_v", "to_out.0" }) { // each value at another strength
            ggml_tensor * m = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            ggml_set_zero(m);
            for (int i = 0; i < n; i++) {
                ((float *) m->data)[(size_t) i * n + i] = 1.0f + 0.1f * (i % 7) * (p[3] == 'q') + 0.2f * (i % 3) * (p[3] == 'k');
            }
            w[std::string("v.gen.dit.a.") + p + ".weight"] = m;
        }
        mtmd_model model;
        mtmd_graph_sd g(model, w);
        ggml_tensor * x = ggml_new_tensor_3d(g.ctx0, GGML_TYPE_F32, n, n_q, n_passes);
        ggml_set_input(x);
        ggml_tensor * out = g.attention(x, x, "dit.a", n_head);
        ggml_set_output(out);
        ggml_cgraph * gf = ggml_new_graph(g.ctx0);
        ggml_build_forward_expand(gf, out);
        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        ggml_gallocr_alloc_graph(alloc.get(), gf);
        std::vector<float> in(ggml_nelements(x)), got(ggml_nelements(out));
        for (size_t i = 0; i < in.size(); i++) {
            in[i] = std::sin(0.7f * i);
        }
        ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
        ggml_backend_graph_compute(backend.get(), gf);
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        double off = 0.0;
        for (int p = 0; p < n_passes; p++) for (int h = 0; h < n_head; h++) for (int q = 0; q < n_q; q++) {
            auto at = [&](int row, int i) { return (double) in[(size_t) (p * n_q + row) * n + h * d + i]; };
            std::vector<double> e(n_q);
            double sum = 0.0;
            for (int k = 0; k < n_q; k++) {
                for (int i = 0; i < d; i++) { const int c = h * d + i; e[k] += at(q, i) * (1.0 + 0.1 * (c % 7)) * at(k, i) * (1.0 + 0.2 * (c % 3)); }
                sum += e[k] = std::exp(e[k] / std::sqrt((double) d));
            }
            for (int i = 0; i < d; i++) {
                double want = 0.0;
                for (int k = 0; k < n_q; k++) { want += e[k] / sum * at(k, i); }
                off = std::max(off, std::fabs(want - got[(size_t) (p * n_q + q) * n + h * d + i]));
            }
        }
        t.assert_true("heads of " + std::to_string(d) + ": off by " + std::to_string(off), out->ne[0] == n && out->ne[1] == n_q && out->ne[2] == n_passes && off < 2e-3);
    }
}

static void test_sd_levels(testing & t) {
    auto close_to = [&](const std::string & what, double want, double got) { t.assert_true(what + ": " + std::to_string(got) + ", not " + std::to_string(want), std::fabs(got - want) < 1e-3 * std::max(1.0, std::fabs(want))); };
    const auto s = mtmd_gen_image_schedule("discrete", 20, 0.0f), k = mtmd_gen_image_schedule("karras", 20, 0.0f);
    for (const auto * v : { &s, &k }) { // the known ends of its noise
        close_to("highest noise", 14.6146, (*v)[0] / (1.0 - (*v)[0]));
        close_to("lowest noise", 0.0292, (*v)[19] / (1.0 - (*v)[19]));
    }
    close_to("its time", 999.0, mtmd_gen_image_sd_level_of(s[0]).time);
    close_to("time of the second step", 999.0 - 999.0 / 19, mtmd_gen_image_sd_level_of(s[1]).time);
    close_to("no more than the most", 999.0, mtmd_gen_image_sd_level_of(1.0f).time);
    std::vector<float> start = { 2.0f, -1.0f }, change = start;
    mtmd_gen_image_start(start, {}, s[0]);
    const auto first = mtmd_gen_image_sd_level_of(s[0]);
    close_to("noise the network reads first", 2.0 * first.sigma / std::sqrt(first.sigma * first.sigma + 1.0), start[0] * first.scale);
    mtmd_gen_image_start(change, { 4.0f, 8.0f }, 0.25f);
    close_to("a picture to change", 3.5, change[0]);
    close_to("and its second value", 5.75, change[1]);
    // a network that knows the picture and the noise: both kinds of answer give the velocity between them
    const float picture = 0.8f, noise = -1.7f;
    for (float level : { s[0], s[7], s[19] }) {
        const auto l = mtmd_gen_image_sd_level_of(level);
        const std::vector<float> x = { ((1.0f - level) * picture + level * noise) * l.scale };
        const float a = 1.0f / std::sqrt(1.0f + l.sigma * l.sigma);
        std::vector<float> as_noise = { noise }, as_v = { a * noise - l.sigma * a * picture };
        mtmd_gen_image_sd_velocity(l, false, x, as_noise);
        mtmd_gen_image_sd_velocity(l, true, x, as_v);
        close_to("from the noise", noise - picture, as_noise[0]);
        close_to("from the velocity", noise - picture, as_v[0]);
    }
}

static void test_clip_tokens(testing & t) {
    using ids = std::vector<int32_t>;
    alike(t, "a prompt", ids({ 320, 1125, 539, 320, 2368 }), mtmd_gen_image_clip_tokens("a photo of a cat"));
    alike(t, "capitals and white space", ids({ 320, 1125, 539, 320, 2368 }), mtmd_gen_image_clip_tokens("  A photo\n of  a CAT "));
    alike(t, "a longer one", ids({ 320, 8853, 539, 550, 18376, 6765, 320, 4558 }), mtmd_gen_image_clip_tokens("a photograph of an astronaut riding a horse"));
    alike(t, "signs stand alone", mtmd_gen_image_clip_tokens("cat , 1 2"), mtmd_gen_image_clip_tokens("cat,12"));
    alike(t, "nothing", ids(), mtmd_gen_image_clip_tokens(" "));
    const auto none = mtmd_gen_image_clip_chunks({}, true), two = mtmd_gen_image_clip_chunks(ids(76, 5), false);
    t.assert_equal("one run without a prompt", (size_t) 77, none.size());
    t.assert_true("begin, end and padding", none[0] == 49406 && none[1] == 49407 && none[76] == 49407);
    t.assert_equal("two runs", (size_t) 154, two.size());
    t.assert_true("each with its ends", two[76] == 49407 && two[77] == 49406 && two[78] == 5 && two[79] == 49407 && two[80] == 0);
}

// a file with everything, its vectors in half precision
static void test_one_file_sd(testing & t) {
    const std::vector<small_tensor> tensors = {
        { "model.diffusion_model.input_blocks.0.0.weight", { 3, 3, 4, 32 } }, { "model.diffusion_model.input_blocks.0.0.bias", { 32 } },
        { "model.diffusion_model.input_blocks.1.1.proj_in.weight", { 1, 1, 32, 32 } },
        { "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight", { 1024, 2 } },
        { "first_stage_model.decoder.conv_in.weight", { 3, 3, 4, 8 } }, { "first_stage_model.post_quant_conv.weight", { 1, 1, 4, 4 } },
        { "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight", { 1024, 3 } },
        { "cond_stage_model.transformer.text_model.encoder.layers.10.self_attn.out_proj.weight", { 8, 8 } },
        { "alphas_cumprod", { 10 } },
    };
    for (const bool base : { false, true }) {
        const std::string path = base ? "test-mtmd-parts-sd-2-1-base.gguf" : "test-mtmd-parts-sd-2-1.gguf";
        t.assert_true("file written", write_long_names(path, tensors));
        const auto given = mtmd_models_sort(path);
        t.assert_true("no text model is asked for", given.text.empty() && given.media == path);
        const auto parts = mtmd_parts_open(path);
        gguf_context * g = parts.gguf.get();
        t.assert_equal("kind", std::string("stable_diffusion"), std::string(gguf_get_val_str(g, gguf_find_key(g, "clip.gen.image.projector_type"))));
        t.assert_equal("2.1 gives a velocity, its base the noise", !base, gguf_get_val_bool(g, gguf_find_key(g, "clip.gen.image.sampling.v_prediction")));
        t.assert_equal("pixels", base ? 512u : 768u, gguf_get_val_u32(g, gguf_find_key(g, "clip.gen.image.sampling.size")));
        auto shape = [&](const char * name) { const ggml_tensor * x = ggml_get_tensor(parts.meta.get(), name); return x ? std::vector<int64_t>(x->ne, x->ne + ggml_n_dims(x)) : std::vector<int64_t>(); };
        alike(t, "a convolution of single cells is a matrix", std::vector<int64_t>({ 32, 32 }), shape("v.gen.dit.input_blocks.1.1.proj_in.weight"));
        alike(t, "the text encoder", std::vector<int64_t>({ 8, 8 }), shape("v.gen.text.0.encoder.layers.10.self_attn.out_proj.weight"));
        alike(t, "a transformer", std::vector<int64_t>({ 1024, 2 }), shape("v.gen.dit.input_blocks.4.1.t.0.attn2.to_k.weight"));
        const auto conv = values_of(parts, "v.gen.vae.decoder.conv_in.weight"), scale = values_of(parts, "v.gen.vae.latent_std");
        t.assert_true("a kernel is converted", conv.size() == 288 && conv[101] == 1.0f && conv[287] == 87.0f);
        t.assert_true("scale of the latent", scale.size() == 4 && std::fabs(scale[0] - 1.0f / 0.18215f) < 1e-5f);
        std::remove(path.c_str());
    }
}

// most children of 1.5 are published like this, and only the GGUF form was read: "has no picture generation model"
static void test_one_file_sd_safetensors(testing & t) {
    const std::vector<small_tensor> tensors = {
        { "model.diffusion_model.input_blocks.0.0.weight", { 3, 3, 4, 32 } }, { "model.diffusion_model.input_blocks.1.1.proj_in.weight", { 1, 1, 32, 32 } },
        { "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight", { 768, 2 } }, { "first_stage_model.decoder.conv_in.weight", { 3, 3, 4, 8 } },
        { "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight", { 768, 3 } }, { "cond_stage_model.logit_scale", { 1 } }, { "model_ema.decay", { 1 } },
    };
    std::string header = "{";
    std::vector<float> data;
    for (const auto & x : tensors) { // the sizes stand in the other order
        std::string shape;
        int64_t n = 1;
        for (const int64_t ne : x.ne) { shape = std::to_string(ne) + (shape.empty() ? "" : ",") + shape; n *= ne; }
        const size_t from = 4 * data.size();
        for (int64_t i = 0; i < n; i++) { data.push_back((float) (i % 100)); }
        header += std::string(from ? "," : "") + "\"" + x.name + R"(":{"dtype":"F32","shape":[)" + shape + R"(],"data_offsets":[)" + std::to_string(from) + "," + std::to_string(4 * data.size()) + "]}";
    }
    const std::string path = "test-mtmd-parts-sd15-lcm.safetensors";
    t.assert_true("file written", write_safetensors(path, header + "}", data));
    const auto given = mtmd_models_sort(path);
    t.assert_true("it is a model of its own", given.text.empty() && given.media == path);
    const auto parts = mtmd_parts_open(path);
    gguf_context * g = parts.gguf.get();
    t.assert_equal("kind", std::string("stable_diffusion"), std::string(gguf_get_val_str(g, gguf_find_key(g, "clip.gen.image.projector_type"))));
    t.assert_equal("steps of its name", 4u, gguf_get_val_u32(g, gguf_find_key(g, "clip.gen.image.sampling.steps")));
    t.assert_equal("only what the model needs, and the two scales", (int64_t) 7, gguf_get_n_tensors(g));
    const ggml_tensor * m = ggml_get_tensor(parts.meta.get(), "v.gen.dit.input_blocks.4.1.t.0.attn2.to_k.weight");
    t.assert_true("a matrix the right way round", m && m->ne[0] == 768 && m->ne[1] == 2);
    const auto conv = values_of(parts, "v.gen.vae.decoder.conv_in.weight");
    t.assert_true("a kernel is converted", conv.size() == 288 && conv[101] == 1.0f && conv[287] == 87.0f);
    std::remove(path.c_str());
}

// only the name of a file tells that it was made for few steps: without that it ran 20 of them, with guidance
static void test_few_steps_sd(testing & t) {
    const std::vector<small_tensor> tensors = {
        { "model.diffusion_model.input_blocks.0.0.weight", { 3, 3, 4, 32 } }, { "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight", { 2048, 2 } },
        { "first_stage_model.decoder.conv_in.weight", { 3, 3, 4, 8 } }, { "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight", { 1024, 3 } },
    };
    struct want { const char * file, * schedule, * sampler; uint32_t steps, size; float cfg; };
    for (const want & w : { want{ "test-xl-base.gguf", "", "", 20, 1024, 7.0f }, want{ "test-xl_lightning_4step.gguf", "sgm_uniform", "", 4, 1024, 1.0f }, want{ "test-xl_lcm.gguf", "", "lcm", 4, 1024, 1.0f }, want{ "test-xl_turbo.gguf", "", "", 4, 512, 1.0f } }) {
        t.assert_true("file written", write_long_names(w.file, tensors));
        const auto parts = mtmd_parts_open(w.file);
        gguf_context * g = parts.gguf.get();
        const auto text = [&](const char * key) { const int64_t k = gguf_find_key(g, key); return std::string(k < 0 ? "" : gguf_get_val_str(g, k)); };
        t.assert_equal(std::string(w.file) + " steps",    w.steps, gguf_get_val_u32(g, gguf_find_key(g, "clip.gen.image.sampling.steps")));
        t.assert_equal(std::string(w.file) + " guidance", w.cfg,   gguf_get_val_f32(g, gguf_find_key(g, "clip.gen.image.sampling.cfg_scale")));
        t.assert_equal(std::string(w.file) + " pixels",   w.size,  gguf_get_val_u32(g, gguf_find_key(g, "clip.gen.image.sampling.size")));
        t.assert_equal(std::string(w.file) + " schedule", std::string(w.schedule), text("clip.gen.image.sampling.schedule"));
        t.assert_equal(std::string(w.file) + " sampler",  std::string(w.sampler),  text("clip.gen.image.sampling.sampler"));
        std::remove(w.file);
    }
}

// every new model came with names that the reader refused, each time others: Qwen-Image, Stable Diffusion, LTX
static void test_long_names(testing & t) {
    const std::string path = "test-mtmd-long-names.gguf", again = "test-mtmd-long-names-again.gguf", same(200, 'n');
    { // the server asks of a file that is none too: that is an answer and no error on its console
        std::ofstream(path, std::ios::binary) << std::string(8, '\x02') + "{}";
        static int n_errors;
        n_errors = 0;
        ggml_log_set([](ggml_log_level level, const char *, void *) { n_errors += level == GGML_LOG_LEVEL_ERROR; }, nullptr);
        t.assert_true("no GGUF file", gguf_init_from_file_long_names(path.c_str(), { true, nullptr }) == nullptr);
        ggml_log_set(nullptr, nullptr);
        t.assert_equal("errors", 0, n_errors);
    }
    const std::string a = same + ".weight", b = same + ".bias"; // alike in all that a tensor can hold of them
    t.assert_true("file written", write_long_names(path, { { a.c_str(), { 3, 5 } }, { b.c_str(), { 7 } }, { "short", { 2 } } }));
    t.assert_true("without being asked for they are refused", gguf_init_from_file(path.c_str(), { true, nullptr }) == nullptr);
    for (const bool copied : { false, true }) {
        ggml_context * tensors = nullptr;
        gguf_context_ptr g(gguf_init_from_file_long_names((copied ? again : path).c_str(), { true, &tensors }));
        ggml_context_ptr owner(tensors);
        t.assert_true("read", g && gguf_get_n_tensors(g.get()) == 3);
        if (!g) {
            return;
        }
        t.assert_true("whole names", a == gguf_get_tensor_name(g.get(), 0) && b == gguf_get_tensor_name(g.get(), 1) && std::string("short") == gguf_get_tensor_name(g.get(), 2));
        t.assert_true("found by them", gguf_find_tensor(g.get(), a.c_str()) == 0 && gguf_find_tensor(g.get(), b.c_str()) == 1 && gguf_find_tensor(g.get(), same.c_str()) == -1);
        t.assert_true("each with its own size and place", gguf_get_tensor_size(g.get(), 0) == 60 && gguf_get_tensor_size(g.get(), 1) == 28 && gguf_get_tensor_offset(g.get(), 1) == 64);
        const ggml_tensor * first = ggml_get_first_tensor(tensors);
        t.assert_true("a tensor has the beginning", first && first->ne[1] == 5 && a.compare(0, GGML_MAX_NAME - 1, first->name) == 0);
        t.assert_true("written again", copied || gguf_write_to_file(g.get(), again.c_str(), true));
    }
    std::remove(path.c_str());
    std::remove(again.c_str());
}

// LTX as it is published: its network with the names of the file, its VAE and the first matrix behind the text model
static void test_separate_files_ltx(testing & t) {
    const std::string net = "test-mtmd-parts-ltx.gguf", vae = "test-mtmd-parts-ltx-vae.safetensors", rows = "test-mtmd-parts-ltx-connectors.safetensors";
    const std::string all = net + "," + vae + "," + rows;
    const std::vector<small_tensor> tensors = {
        { "patchify_proj.weight", { 128, 64 } },
        { "transformer_blocks.0.ff.net.2.weight", { 256, 64 } }, { "transformer_blocks.1.ff.net.2.weight", { 256, 64 } },
        { "transformer_blocks.0.attn1.to_gate_logits.weight", { 64, 2 } },
        { "transformer_blocks.0.audio_to_video_attn.to_q.weight", { 64, 2 } }, { "transformer_blocks.1.audio_attn1.to_gate_logits.weight", { 32, 1 } }, { "transformer_blocks.1.video_to_audio_attn.to_gate_logits.weight", { 32, 1 } }, { "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1.weight", { 256, 64 } },
        { "adaln_single.emb.timestep_embedder.linear_1.weight", { 256, 64 } },
        { "audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_gate_logits.weight", { 16, 2 } },
        { "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_gate_logits.weight", { 32, 2 } },
        { "video_embeddings_connector.learnable_registers", { 32, 4 } },
    };
    std::vector<float> values(8 * 16 + 16);
    for (size_t i = 0; i < values.size(); i++) { values[i] = (float) i; }
    t.assert_true("network and matrix written", write_long_names(net, tensors) && write_safetensors(rows,
        R"({"text_embedding_projection.video_aggregate_embed.weight":{"dtype":"F32","shape":[16,8],"data_offsets":[0,512]},)"
        R"("text_embedding_projection.video_aggregate_embed.bias":{"dtype":"F32","shape":[16],"data_offsets":[512,576]}})", values));
    values.resize(2 * 4 * 3 + 8);
    t.assert_true("VAE written", write_safetensors(vae,
        R"({"decoder.up_blocks.0.res_blocks.0.conv1.conv.weight":{"dtype":"F32","shape":[2,4,3,1,1],"data_offsets":[0,96]},)"
        R"("per_channel_statistics.mean-of-means":{"dtype":"F32","shape":[4],"data_offsets":[96,112]},)"
        R"("per_channel_statistics.std-of-means":{"dtype":"F32","shape":[4],"data_offsets":[112,128]}})", values));

    const auto given = mtmd_models_sort(vae + "," + net + "," + rows);
    t.assert_true("none of them is a text model", given.text.empty());
    const auto parts = mtmd_parts_open(all);
    gguf_context * g = parts.gguf.get();
    auto number = [&](const char * key) { return (int) gguf_get_val_u32(g, gguf_find_key(g, (std::string("clip.gen.image.") + key).c_str())); };
    t.assert_equal("kind", std::string("ltx"), std::string(gguf_get_val_str(g, gguf_find_key(g, "clip.gen.image.projector_type"))));
    alike(t, "width, blocks, heads, steps, states of the text", std::vector<int>({ 64, 2, 2, 8, 8 }),
        { number("embedding_length"), number("block_count"), number("attention.head_count"), number("sampling.steps"), number("projection_dim") });
    int n_sound = 0;
    for (const auto & [name, offset] : parts.offsets) {
        n_sound += name.find("audio") != std::string::npos || name.find("av_ca") != std::string::npos;
    }
    t.assert_equal("the half that makes sound stays out", 0, n_sound);
    const auto gate = values_of(parts, "v.gen.text.connector.blocks.0.attn1.to_gate_logits.weight"), time = values_of(parts, "v.gen.dit.adaln_single.emb.linear_1.weight");
    t.assert_true("the longest name has its own values", gate.size() == 64 && gate[0] == 0.0f && gate[63] == 63.0f);
    t.assert_true("and the one of the noise level", time.size() == 256 * 64 && time[101] == 1.0f);
    const auto to_rows = values_of(parts, "v.gen.text.to_rows.weight"), bias = values_of(parts, "v.gen.text.to_rows.bias");
    t.assert_true("the matrix behind the text model", to_rows.size() == 128 && to_rows[127] == 127.0f && bias.size() == 16 && bias[0] == 128.0f);
    alike(t, "a kernel for each frame", std::vector<float>({ 1, 4, 7, 10, 13, 16, 19, 22 }), values_of(parts, "v.gen.vae.decoder.up_blocks.0.resnets.0.conv1.conv.weight.1"));
    alike(t, "mean of the latent", std::vector<float>({ 24, 25, 26, 27 }), values_of(parts, "v.gen.vae.latent_mean"));
    t.assert_true("LTX 2.3 leaves the sampler open", gguf_find_key(g, "clip.gen.image.sampling.sampler") < 0);
    t.assert_true("one file short is refused", parts_refused(net + "," + vae));

    // with a sound decoder the other half comes too, in names that fit
    const std::string sound = "test-mtmd-parts-ltx-sound.safetensors";
    values.resize(64);
    std::vector<float> filter = { 1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1 };
    std::copy(filter.begin(), filter.end(), values.begin() + 40);
    t.assert_true("sound decoder written", write_safetensors(sound,
        R"({"vocoder.vocoder.conv_pre.weight":{"dtype":"F32","shape":[2,3,4],"data_offsets":[0,96]},"vocoder.bwe_generator.resblocks.14.acts2.1.act.alpha":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
        R"("vocoder.vocoder.ups.3.weight":{"dtype":"F32","shape":[2,3,4],"data_offsets":[0,96]},"vocoder.vocoder.act_post.upsample.filter":{"dtype":"F32","shape":[1,1,12],"data_offsets":[160,208]},)"
        R"("audio_vae.decoder.up.1.upsample.conv.conv.weight":{"dtype":"F32","shape":[2,3,2,2],"data_offsets":[0,96]},"audio_vae.encoder.conv_in.conv.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
        R"("audio_vae.per_channel_statistics.mean-of-means":{"dtype":"F32","shape":[4],"data_offsets":[16,32]},"vocoder.mel_stft.stft_fn.inverse_basis":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", values)
        && write_safetensors(rows,
        R"({"text_embedding_projection.video_aggregate_embed.weight":{"dtype":"F32","shape":[4,8],"data_offsets":[0,128]},"text_embedding_projection.video_aggregate_embed.bias":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},)"
        R"("text_embedding_projection.audio_aggregate_embed.weight":{"dtype":"F32","shape":[2,8],"data_offsets":[0,64]},"text_embedding_projection.audio_aggregate_embed.bias":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}})", values));
    const auto both = mtmd_parts_open(all + "," + sound);
    std::vector<std::string> of_sound;
    for (const auto & [name, offset] : both.offsets) {
        if (name.find("sound") != std::string::npos || name.find("av_ca") != std::string::npos || name.find(".audio_") != std::string::npos || name.find(".video_to_") != std::string::npos) { of_sound.push_back(both.full.count(name) ? both.full.at(name) : name); }
    }
    std::sort(of_sound.begin(), of_sound.end());
    t.assert_true("the half that makes sound: " + std::to_string(of_sound.size()) + " tensors", of_sound == std::vector<std::string>({ "v.gen.dit.av_ca_video.emb.linear_1.weight", "v.gen.dit.transformer_blocks.0.audio_to_video_attn.to_q.weight", "v.gen.dit.transformer_blocks.1.audio_attn1.to_gate_logits.weight", "v.gen.dit.transformer_blocks.1.video_to_audio_attn.to_gate_logits.weight", "v.gen.sound.down", "v.gen.sound.first.conv_pre.weight",
        "v.gen.sound.first.ups.3.0.weight", "v.gen.sound.latent_mean", "v.gen.sound.second.resblocks.14.activations.3.act.alpha", "v.gen.sound.up", "v.gen.sound.up.1.upsample.conv.weight", "v.gen.sound.up3",
        "v.gen.text.sound_connector.blocks.0.attn1.to_gate_logits.weight", "v.gen.text.sound_to_rows.bias", "v.gen.text.sound_to_rows.weight" }));
    alike(t, "speeds of its waves", std::vector<float>({ 1.0f, std::exp(1.0f) }), values_of(both, "v.gen.sound.second.resblocks.14.activations.3.act.alpha"));
    std::remove(sound.c_str());

    // LTX 2.5: the matrix lies in the file of the text model, which is given once and serves as both
    auto newer = tensors;
    newer.push_back({ "keyframes_abs_pos_embedding", { 64, 1 } });
    values.resize(128 + 16 + 4);
    t.assert_true("LTX 2.5 written", write_long_names(net, newer) && write_safetensors(rows,
        R"({"text_embedding_projection.video_aggregate_embed.weight":{"dtype":"F32","shape":[16,8],"data_offsets":[0,512]},)"
        R"("text_embedding_projection.video_aggregate_embed.bias":{"dtype":"F32","shape":[16],"data_offsets":[512,576]},)"
        R"("model.embed_tokens.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[576,592]}})", values));
    const auto sorted = mtmd_models_sort(all);
    t.assert_equal("the text model of LTX 2.5", rows, sorted.text);
    const auto parts25 = mtmd_parts_open(all);
    gguf_context * g25 = parts25.gguf.get();
    t.assert_equal("its sampler", std::string("euler_a"), std::string(gguf_get_val_str(g25, gguf_find_key(g25, "clip.gen.image.sampling.sampler"))));
    t.assert_equal("the matrix behind its text model", (size_t) 128, values_of(parts25, "v.gen.text.to_rows.weight").size());
    t.assert_equal("the vector of the first frame", (size_t) 64, values_of(parts25, "v.gen.dit.keyframes_abs_pos_embedding").size());
    for (const auto & path : { net, vae, rows }) {
        std::remove(path.c_str());
    }
}

// MiniMax H3 as it is published: its network, the decoders of the pictures and of the sound
static void test_separate_files_h3(testing & t) {
    const std::string net = "test-mtmd-parts-h3.gguf", vae = "test-mtmd-parts-h3-vae.safetensors", sound = "test-mtmd-parts-h3-sound.safetensors";
    const std::vector<small_tensor> tensors = {
        { "video_patch_proj.weight", { 96, 64 } }, { "condition_proj.weight", { 40, 64 } }, { "hyperflow_sigmas", { 7 } }, { "token_refiner.final_norm.weight", { 64 } },
        { "token_refiner.blocks.0.mlp.fc2.weight", { 32, 64 } }, { "token_refiner.blocks.0.attn.out_proj.weight", { 32, 64 } }, { "token_refiner.blocks.0.attn.q_norm.weight", { 16 } },
        { "blocks.0.mlp.fc2.weight", { 32, 64 } }, { "blocks.1.mlp.fc2.down.weight", { 32, 8 } },
    };
    std::vector<float> values(64);
    for (size_t i = 0; i < values.size(); i++) { values[i] = (float) i; }
    t.assert_true("files written", write_long_names(net, tensors) && write_safetensors(vae,
        R"({"decoder.x_embedder.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[0,32]},"post_quant_conv.weight":{"dtype":"F32","shape":[2,2,1,1,1],"data_offsets":[32,48]},)"
        R"("latents_mean":{"dtype":"F32","shape":[2],"data_offsets":[48,56]},"latents_std":{"dtype":"F32","shape":[2],"data_offsets":[56,64]},)"
        R"("encoder.conv_in.weight":{"dtype":"F32","shape":[2],"data_offsets":[64,72]}})", values) && write_safetensors(sound,
        R"({"decoder.conv_pre.weight":{"dtype":"F32","shape":[2,3,4],"data_offsets":[0,96]},"decoder.activation_post.act.alpha":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
        R"("decoder.activation_post.act.beta":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"decoder.activation_post.upsample.filter":{"dtype":"F32","shape":[1,1,12],"data_offsets":[96,144]},)"
        R"("encoder.block.0.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", values));
    t.assert_true("none of them is a text model", mtmd_models_sort(sound + "," + vae + "," + net).text.empty());
    const auto parts = mtmd_parts_open(net + "," + vae + "," + sound);
    gguf_context * g = parts.gguf.get();
    auto number = [&](const char * key) { return (int) gguf_get_val_u32(g, gguf_find_key(g, (std::string("clip.gen.image.") + key).c_str())); };
    t.assert_equal("kind", std::string("minimax_h3"), std::string(gguf_get_val_str(g, gguf_find_key(g, "clip.gen.image.projector_type"))));
    alike(t, "width, blocks, heads, steps, width of the text", std::vector<int>({ 64, 2, 2, 6, 40 }),
        { number("embedding_length"), number("block_count"), number("attention.head_count"), number("sampling.steps"), number("projection_dim") });
    t.assert_true("what prepares the prompt is a part of its own", parts.offsets.count("v.gen.text.condition_proj.weight") && parts.offsets.count("v.gen.text.token_refiner.final_norm.weight") &&
        parts.offsets.count("v.gen.dit.blocks.1.mlp.fc2.down.weight"));
    for (const auto & [name, offset] : parts.offsets) {
        t.assert_true("no encoder: " + name, name.find("encoder") == std::string::npos);
    }
    alike(t, "statistics of the latent", std::vector<float>({ 12, 13 }), values_of(parts, "v.gen.vae.latent_mean"));
    alike(t, "shape of a kernel of the sound", std::vector<int64_t>({ 4, 3, 2 }), { ggml_get_tensor(parts.meta.get(), "v.gen.sound.decoder.conv_pre.weight")->ne[0],
        ggml_get_tensor(parts.meta.get(), "v.gen.sound.decoder.conv_pre.weight")->ne[1], ggml_get_tensor(parts.meta.get(), "v.gen.sound.decoder.conv_pre.weight")->ne[2] });
    alike(t, "alpha", std::vector<float>({ 1.0f, std::exp(1.0f) }), values_of(parts, "v.gen.sound.decoder.activation_post.act.alpha"));
    alike(t, "1 / beta", std::vector<float>({ 1.0f, 1.0f / std::exp(1.0f) }), values_of(parts, "v.gen.sound.decoder.activation_post.act.beta"));
    alike(t, "the filter for doubling", std::vector<float>({ 70, 66, 62, 58, 54, 50, 0, 0, 68, 64, 60, 56, 52, 48 }), values_of(parts, "v.gen.sound.up"));
    t.assert_true("without the sound", !parts_refused(net + "," + vae));
    for (const auto & path : { net, vae, sound }) {
        std::remove(path.c_str());
    }
}

int main(int argc, char ** argv) {
    testing t(std::cout);
    if (argc > 1) {
        t.set_filter(argv[1]);
    }
    ggml_backend_load_all();
    t.test("the seed is 0 when none is given", [](testing & t) {
        t.assert_true("speech", mtmd_helper_gen_audio_inp_default().seed == 0);
    });
    t.test("separate files", test_separate_files);
    t.test("separate files of FLUX.2", test_separate_files_flux);
    t.test("separate files of LTX", test_separate_files_ltx);
    t.test("separate files of MiniMax H3", test_separate_files_h3);
    t.test("Idol", test_idol);
    t.test("FLiTo", test_flito);
    t.test("MoGe", test_moge);
    t.test("Grog3D", test_grog3d);
    t.test("Direct3D", test_direct3d);
    t.test("names of any length", test_long_names);
    t.test("noise levels", test_sigmas);
    t.test("sequence layout", test_layout);
    t.test("sequence layout of FLUX.2", test_layout_flux);
    t.test("separate files of FLUX.3", test_separate_files_flux3);
    t.test("LoRAs mixed into the weights", test_loras);
    t.test("size of an input picture", test_fit_size);
    t.test("noise", test_philox);
    t.test("latent packing", test_pack);
    t.test("frame groups and positions", test_frames);
    t.test("tiles", test_tiles);
    t.test("tokens of latent cells", test_patchify);
    t.test("pixels to bytes", test_to_rgba);
    t.test("schedules", test_schedule);
    t.test("samplers", test_sampler);
    t.test("parts of a step used again", test_step_reuse);
    for (bool older : { false, true }) {
        const std::string of = older ? " (Wan 2.1)" : "";
        t.test("VAE in groups of frames" + of, [&](testing & t) { test_vae_groups(t, older); });
        t.test("VAE on several GPUs" + of, [&](testing & t) { test_vae_parts(t, older); });
    }
    t.test("a video network in pieces", test_video_network_in_pieces);
    t.test("the FLUX.2 network in pieces", test_flux_network_in_pieces);
    t.test("separate files of Ideogram", test_separate_files_ideogram);
    t.test("the Ideogram network in pieces", test_ideogram_network_in_pieces);
    t.test("separate files of Z-Image", test_separate_files_z_image);
    t.test("separate files of Ming-Image", test_separate_files_ming);
    t.test("separate files of MOSS-Image", test_separate_files_moss_image);
    t.test("separate files of Kandinsky ImageSR", test_separate_files_kandinsky_sr);
    t.test("separate files of TRELLIS.2", test_separate_files_object);
    t.test("separate files of MAGI 2", test_separate_files_magi);
    t.test("the Z-Image network in pieces", test_z_image_network_in_pieces);
    t.test("the Ming-Image network in pieces", test_ming_network_in_pieces);
    t.test("the text encoder of Ming-Image", test_ming_text);
    t.test("the turned heads of MOSS-Image", test_moss_image_turns);
    t.test("the MOSS-Image network in pieces", test_moss_image_network_in_pieces);
    t.test("the noise levels of Ideogram", test_ideogram_schedule);
    t.test("the FLUX.3 network in pieces", test_flux3_network_in_pieces);
    t.test("the FLUX.2 VAE", test_flux_vae);
    t.test("separate files of Krea 2", test_separate_files_krea);
    t.test("the Krea 2 network in pieces", test_krea_network_in_pieces);
    t.test("the LTX network in pieces", test_ltx_network_in_pieces);
    t.test("the LTX network with its sound", test_ltx_network_with_sound);
    t.test("the sound decoder of LTX", test_ltx_sound);
    t.test("the network of Stable Diffusion", test_sd_network);
    t.test("the attention of Stable Diffusion", test_sd_attention);
    t.test("the groups and the places of LTX", test_ltx);
    t.test("the rows of the sound of LTX", test_ltx_sound_rows);
    t.test("names of tensors", test_tensor_names);
    t.test("the frames, sound and places of MiniMax H3", test_h3);
    t.test("the MiniMax H3 network in pieces", test_h3_network_in_pieces);
    t.test("separate files of ACE-Step", test_separate_files_ace);
    t.test("the texts of ACE-Step", test_ace_texts);
    t.test("the ACE-Step network on several GPUs", test_ace_network_on_gpus);
    t.test("HAT with values beyond half precision", test_hat_large_values);
    t.test("the sizes of the SeedVR2 VAE", test_seedvr2_vae_sizes);
    t.test("the sound decoder of ACE-Step", test_ace_sound);
    t.test("published NVFP4 numbers", test_nvfp4_tiles);
    t.test("Stable Audio 3", test_stable_audio);
    t.test("MAGI 2", test_magi);
    t.test("the sound of MAGI 2", test_magi_sound);
    t.test("a read beside a move", test_read_beside_a_move);
    t.test("layers that take turns in RAM", test_layers_rolling);
    t.test("separate files of Stable Audio 3", test_separate_files_stable_audio);
    t.test("the sound decoder of MiniMax H3", test_h3_sound);
    t.test("the picture decoder of MiniMax H3", test_h3_pictures);
    t.test("the noise of Stable Diffusion", test_sd_levels);
    t.test("two passes with experts stop in turn", test_passes_stop_in_turn);
    t.test("the tokens of CLIP", test_clip_tokens);
    t.test("one file of Stable Diffusion", test_one_file_sd);
    t.test("one safetensors file of Stable Diffusion", test_one_file_sd_safetensors);
    t.test("a model of few steps is known by its name", test_few_steps_sd);
    t.test("weights straight from the drive", test_read_from_drive);
    return t.summary();
}
