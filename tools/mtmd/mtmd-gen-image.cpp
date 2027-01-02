#include "mtmd-gen-image.h"
#include "upscale-frames-fork.h"

#include <chrono>
#include "mtmd-parts.h"
#include "mtmd-split.h"
#include "mtmd-split-card.h"
#include "llama-fork.h"
#include "../../src/llama-layerlist-fork.h"
#include "../../src/llama-passplan-fork.h" // ppx_passes: the fewest pieces that have room

#include "ggml-backend.h"
#include "mtmd-impl.h"
#include "llama.h"

LLAMA_API size_t llama_layer_pool_room_fork(ggml_backend_dev_t dev); // src/llama-moecache-fork.cpp (no header edit)
LLAMA_API size_t llama_layer_pool_front_fork(ggml_backend_dev_t dev);
extern "C" GGML_API bool ggml_backend_sched_dense_known_fork(ggml_backend_sched_t sched); // ggml-backend.cpp: the graph is worth placing once more

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <future>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>

extern "C" GGML_API void ggml_backend_sched_reserve_size_placed_fork(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes);
LLAMA_API size_t llama_layer_pool_need_fork(ggml_backend_sched_t sched, ggml_backend_dev_t dev, size_t graph, size_t cap); // src/llama-moecache-fork.cpp (no header edit)

LLAMA_API double llama_link_gbs_fork(ggml_backend_dev_t dev); // src/llama-gpu-probe-fork.cpp

// on a line through 0.5 at 256 tokens and this point
static float shift_on_line(int n_tokens, float max_tokens, float max_shift) {
    const float base_shift = 0.5f, base_tokens = 256.0f;
    const float slope = (max_shift - base_shift) / (max_tokens - base_tokens);
    return std::exp((float) n_tokens * slope + base_shift - slope * base_tokens);
}

float mtmd_gen_image_shift(int n_tokens)      { return shift_on_line(n_tokens, 8192.0f, 0.9f); }
float mtmd_gen_image_shift_krea(int n_tokens) { return shift_on_line(n_tokens, 6400.0f, 1.15f); }
float mtmd_gen_image_shift_ideogram(int n_tokens) { return std::exp(1.25f) * std::pow(n_tokens / 1024.0f, 0.25f); } // published: a mean of 1.25 at 512 x 512 pixels

float mtmd_gen_image_shift_flux(int n_tokens, int n_steps) {
    // a line over the tokens for 10 and one for 200 steps, between them by the number of steps; large pictures take the second one alone
    const float at_200 = 0.00016927f * n_tokens + 0.45666666f, at_10 = 8.73809524e-05f * n_tokens + 1.89833333f;
    return std::exp(n_tokens > 4300 ? at_200 : at_200 + (at_200 - at_10) / 190.0f * (n_steps - 200));
}

std::vector<float> mtmd_gen_image_sigmas(int n_steps, int n_tokens, float shift, float terminal) {
    if (shift <= 0.0f) {
        shift = mtmd_gen_image_shift(n_tokens);
    }

    std::vector<float> sigmas(n_steps + 1, 0.0f);
    for (int i = 0; i < n_steps; i++) {
        const float t = 1.0f - (float) i / (float) n_steps;
        sigmas[i] = shift / (shift + (1.0f / t - 1.0f));
    }
    if (n_steps > 1 && terminal > 0.0f) {
        const float stretch = (1.0f - sigmas[n_steps - 1]) / (1.0f - terminal);
        for (int i = 0; i < n_steps; i++) {
            sigmas[i] = 1.0f - (1.0f - sigmas[i]) / stretch;
        }
    }
    return sigmas;
}

mtmd_gen_image_layout mtmd_gen_image_layout_flux(int n_text, int rows, int cols) {
    mtmd_gen_image_layout res;
    res.n_prefix = n_text;
    for (int i = 0; i < n_text + rows * cols; i++) {
        const int cell = i - n_text;
        res.pos[0].push_back(cell < 0 ? 0 : cell / cols);
        res.pos[1].push_back(cell < 0 ? 0 : cell % cols);
        res.pos[2].push_back(cell < 0 ? i : 0);
    }
    return res;
}

mtmd_gen_image_layout mtmd_gen_image_layout_refs(int n_text, const std::vector<std::pair<int, int>> & sizes) {
    mtmd_gen_image_layout res = mtmd_gen_image_layout_flux(n_text, sizes[0].first, sizes[0].second);
    for (size_t p = 1; p < sizes.size(); p++) {
        const auto next = mtmd_gen_image_layout_flux(0, sizes[p].first, sizes[p].second);
        for (int i = 0; i < 3; i++) { res.pos[i].insert(res.pos[i].end(), next.pos[i].begin(), next.pos[i].end()); }
    }
    if (sizes.size() > 1) {
        res.which.assign(n_text, 0);
        for (size_t p = 0; p < sizes.size(); p++) { res.which.insert(res.which.end(), (size_t) sizes[p].first * sizes[p].second, p + 1 < sizes.size() ? 10 * ((int) p + 1) : 0); }
    }
    return res;
}

mtmd_gen_image_layout mtmd_gen_image_layout_ideogram(int n_text, const std::vector<std::pair<int, int>> & sizes) {
    mtmd_gen_image_layout res;
    res.n_prefix = n_text;
    auto add = [&](int start, int row, int col) { const int at[3] = { start, start + row, start + col }; for (int i = 0; i < 3; i++) { res.pos[i].push_back(at[i]); } };
    for (int i = 0; i < n_text; i++) { add(i, 0, 0); }
    int start = n_text;
    for (size_t p = 0; p < sizes.size(); p++) {
        const bool given = p + 1 < sizes.size();
        const int rows = sizes[p].first / (given ? 2 : 1), cols = sizes[p].second / (given ? 2 : 1);
        for (int i = 0; i < rows * cols; i++) { add(given ? start : mtmd_graph_ideogram::image_place, i / cols, i % cols); }
        if (given) { start += std::max(rows, cols) + 1; res.n_given += rows * cols; }
    }
    return res;
}

std::vector<float> mtmd_gen_image_ideogram_given(const std::vector<float> & latent, int rows, int cols, int n_values) {
    std::vector<float> res;
    res.reserve(latent.size());
    for (int at = 0; at < rows / 2 * (cols / 2); at++) {
        for (int cell = 0; cell < 16; cell++) { // 4 x 4 of them, each with all its values. A latent token has a value of its four cells, then the next one
            const int y = at / (cols / 2) * 4 + cell / 4, x = at % (cols / 2) * 4 + cell % 4;
            for (int i = 0; i < n_values / 4; i++) { res.push_back(latent[((size_t) (y / 2) * cols + x / 2) * n_values + i * 4 + y % 2 * 2 + x % 2]); }
        }
    }
    return res;
}

mtmd_gen_image_layout mtmd_gen_image_layout_z_image(int n_text, int rows, int cols) {
    const int n_image = rows * cols, n_tokens = n_text + GGML_PAD(n_image, mtmd_graph_z_image::n_step);
    mtmd_gen_image_layout res;
    res.n_prefix = n_text;
    for (int i = 0; i < n_tokens; i++) {
        const int  cell  = i - n_text;
        const bool image = cell >= 0 && cell < n_image; // else text, or padding behind the picture
        res.pos[0].push_back(cell < 0 ? i + 1 : image ? n_text + 1 : 0);
        res.pos[1].push_back(image ? cell / cols : 0);
        res.pos[2].push_back(image ? cell % cols : 0);
    }
    return res;
}

mtmd_gen_image_layout mtmd_gen_image_layout_ming(int n_text, int rows, int cols) {
    mtmd_gen_image_layout res;
    res.n_prefix = n_text;
    for (int i = 0; i < n_text + rows * cols; i++) {
        const int cell = i - n_text;
        res.pos[0].push_back(cell < 0 ? i + 1 : GGML_PAD(n_text, mtmd_graph_z_image::n_step) + 1);
        res.pos[1].push_back(cell < 0 ? 0 : cell / cols);
        res.pos[2].push_back(cell < 0 ? 0 : cell % cols);
    }
    return res;
}

mtmd_gen_image_layout mtmd_gen_image_layout_moss_image(int n_text, int rows, int cols) {
    mtmd_gen_image_layout res;
    res.n_prefix = n_text;
    for (int i = 0; i < n_text + rows * cols; i++) {
        const int cell = i - n_text;
        res.pos[0].push_back(2 * std::min(i, n_text));
        res.pos[1].push_back(cell < 0 ? 0 : 2 * (cell / cols) - (rows - 1));
        res.pos[2].push_back(cell < 0 ? 0 : 2 * (cell % cols) - (cols - 1));
    }
    return res;
}

mtmd_gen_image_layout mtmd_gen_image_layout_build(const std::vector<int32_t> & slots, const std::vector<std::pair<int, int>> & sizes) {
    mtmd_gen_image_layout res;
    const int n_text = (int) slots.size();
    const int n_inp  = (int) sizes.size() - 1; // input pictures
    int position = 0;

    auto append_image = [&](int image, int text_start) {
        const auto [rows, cols] = sizes[image];
        const int start = res.n_tokens();
        res.segments.push_back({ start, start + rows * cols, text_start, image });
        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < cols; x++) {
                res.pos[0].push_back(position);
                res.pos[1].push_back(y - (rows - rows / 2));
                res.pos[2].push_back(x - (cols - cols / 2));
            }
        }
        position += std::max(rows, cols);
    };

    int next = 0;
    for (int i = 0; i < n_text;) {
        const int begin = i;
        while (i < n_text && slots[i] == slots[begin]) {
            i++;
        }
        if (slots[begin] != 0) {
            if (slots[begin] != next + 1 || next >= n_inp || (i - begin) * 4 != sizes[next].first * sizes[next].second) {
                throw std::runtime_error("the picture slots of the prompt do not match the input pictures");
            }
            append_image(next++, begin);
            continue;
        }
        const int start = res.n_tokens();
        res.segments.push_back({ start, start + i - begin, begin, -1 });
        for (int j = begin; j < i; j++, position++) {
            for (auto & p : res.pos) {
                p.push_back(position);
            }
        }
    }
    if (n_inp < 0 || next != n_inp) {
        throw std::runtime_error("an input picture has no slot in the prompt");
    }
    res.n_prefix = res.n_tokens();
    append_image(next, n_text);
    return res;
}

std::pair<int, int> mtmd_gen_image_fit_size(int width, int height, int64_t area) {
    static constexpr int factor = 32; // pixels per row of the text encoder, which stands for two latent tokens in each direction
    const double w = std::sqrt((double) area * width / height);
    auto round = [](double side) {
        return std::max(factor, (int) std::lround(side / factor) * factor);
    };
    return { round(w), round(w * height / width) };
}

std::vector<float> mtmd_gen_image_philox(uint64_t seed, size_t n, uint32_t draw) {
    static constexpr float to_unit = 2.3283064e-10f; // 1 / 2^32
    static constexpr float two_pi  = 6.2831855f;
    std::vector<float> res(n);
    for (size_t i = 0; i < n; i++) {
        uint32_t c[4] = { draw, 0, (uint32_t) i, (uint32_t) ((uint64_t) i >> 32) };
        uint32_t k[2] = { (uint32_t) seed, (uint32_t) (seed >> 32) };
        for (int round = 0; round < 10; round++) {
            const uint64_t a = (uint64_t) c[0] * 0xD2511F53u;
            const uint64_t b = (uint64_t) c[2] * 0xCD9E8D57u;
            const uint32_t next[4] = { (uint32_t) (b >> 32) ^ c[1] ^ k[0], (uint32_t) b, (uint32_t) (a >> 32) ^ c[3] ^ k[1], (uint32_t) a };
            std::copy(next, next + 4, c);
            k[0] += 0x9E3779B9u;
            k[1] += 0xBB67AE85u;
        }
        // Box-Muller, only the sine half is used
        const float u = (float) c[0] * to_unit + to_unit;
        const float v = (float) c[1] * (to_unit * two_pi) + to_unit * two_pi;
        res[i] = std::sqrt(-2.0f * std::log(u)) * std::sin(v);
    }
    return res;
}

std::vector<float> mtmd_gen_image_pack(const std::vector<float> & planes, int n_channels) {
    const size_t n_tokens = planes.size() / n_channels;
    std::vector<float> res(planes.size());
    for (int c = 0; c < n_channels; c++) {
        for (size_t i = 0; i < n_tokens; i++) {
            res[i * n_channels + c] = planes[c * n_tokens + i];
        }
    }
    return res;
}

// calls f(index of the cell, index of its place in the tokens) for each cell, both in units of n_channels values
template <typename F>
static void each_cell(size_t n_cells, int width, int height, int patch, F f) {
    const size_t n_frame = (size_t) width * height;
    for (size_t i = 0; i < n_cells; i++) {
        const int x = (int) (i % width), y = (int) (i % n_frame / width);
        const size_t token = i / n_frame * (n_frame / (patch * patch)) + (size_t) (y / patch) * (width / patch) + x / patch;
        f(i, token * patch * patch + (y % patch) * patch + x % patch);
    }
}

std::vector<float> mtmd_gen_image_patchify(const std::vector<float> & cells, int n_channels, int width, int height, int patch) {
    std::vector<float> res(cells.size());
    each_cell(cells.size() / n_channels, width, height, patch, [&](size_t cell, size_t place) {
        std::copy_n(&cells[cell * n_channels], n_channels, &res[place * n_channels]);
    });
    return res;
}

std::vector<float> mtmd_gen_image_unpatchify(const std::vector<float> & tokens, int n_channels, int width, int height, int patch) {
    std::vector<float> res(tokens.size());
    each_cell(tokens.size() / n_channels, width, height, patch, [&](size_t cell, size_t place) {
        std::copy_n(&tokens[place * n_channels], n_channels, &res[cell * n_channels]);
    });
    return res;
}

bool mtmd_gen_image_to_rgba(const std::vector<float> & pixels, int width, int height, int n_frames, int p, int n_colors, uint8_t * rgba, bool solid) {
    const int    w = width / p;
    const size_t n_plane = (size_t) w * (height / p), n_frame = n_plane * n_colors * p * p, n_rows = (size_t) height * n_frames;
    GGML_ASSERT(pixels.size() == n_frame * n_frames);
    auto rows = [&](size_t from, size_t to) {
        bool ok = true;
        for (size_t row = from; row < to; row++) {
            const int      y    = (int) (row % height);
            const float *  cell = &pixels[row / height * n_frame + (size_t) (y / p) * w];
            uint8_t *      out  = rgba + row * width * 4;
            for (int x = 0; x < width; x++) {
                for (int c = 0; c < n_colors; c++) {
                    const float v = (cell[x / p + ((c * p + x % p) * p + y % p) * n_plane] + 1.0f) * 127.5f;
                    ok = ok && std::isfinite(v);
                    out[x * 4 + c] = (uint8_t) (std::min(std::max(v, 0.0f), 255.0f) + 0.5f);
                }
                if (solid || n_colors < 4) { out[x * 4 + 3] = 255; }
            }
        }
        return ok;
    };
    // a long clip took 0.7 s on one thread
    const size_t n_threads = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), n_rows);
    std::vector<std::future<bool>> parts;
    for (size_t i = 0; i < n_threads; i++) {
        parts.push_back(std::async(std::launch::async, rows, n_rows * i / n_threads, n_rows * (i + 1) / n_threads));
    }
    bool ok = true;
    for (auto & part : parts) {
        ok = part.get() && ok;
    }
    return ok;
}

std::vector<int> mtmd_gen_image_tiles(int n, int tile, int overlap) {
    std::vector<int> res = { 0 };
    while (res.back() + tile < n) {
        res.push_back(std::min(res.back() + tile - overlap, n - tile));
    }
    return res;
}

std::vector<mtmd_gen_image_tile> mtmd_gen_image_tile_ways(int w, int h) {
    // 8 cells: below that a tile is mostly border
    auto sizes = [](int n) {
        std::vector<int> res = { n };
        for (int parts = 2; ; parts++) {
            int tile = (n + parts - 1) / parts;
            while (parts * tile - (parts - 1) * (tile / 4) < n) {
                tile++;
            }
            if (tile < 8 || tile >= n) {
                return res;
            }
            res.push_back(tile);
        }
    };
    auto cells = [&](const mtmd_gen_image_tile & t) {
        return mtmd_gen_image_tiles(w, t.w, t.w / 4).size() * t.w * mtmd_gen_image_tiles(h, t.h, t.h / 4).size() * t.h;
    };
    std::vector<mtmd_gen_image_tile> res;
    for (int tw : sizes(w)) {
        for (int th : sizes(h)) {
            if (tw < w || th < h) {
                res.push_back({ tw, th });
            }
        }
    }
    std::stable_sort(res.begin(), res.end(), [&](const auto & a, const auto & b) {
        const size_t ca = cells(a), cb = cells(b);
        return ca != cb ? ca < cb : a.w * a.h > b.w * b.h;
    });
    return res;
}

float mtmd_gen_image_tile_share(int n, int tile, int overlap, int start, int i) {
    const float left  = start == 0        ? 1.0f : (i + 1.0f)         / (overlap + 1.0f);
    const float right = start + tile >= n ? 1.0f : (float) (tile - i) / (overlap + 1.0f);
    return std::min(1.0f, std::min(left, right));
}

std::vector<int> mtmd_gen_image_frame_groups(int n_frames) {
    std::vector<int> res(1 + (n_frames - 1) / 4, 4);
    res[0] = 1;
    return res;
}

std::vector<int> mtmd_gen_image_latent_groups(int n_frames, int n_group, int n_ahead) {
    std::vector<int> res;
    for (; n_frames > n_group + n_ahead; n_frames -= n_group) {
        res.push_back(n_group);
    }
    res.push_back(n_frames);
    return res;
}

void mtmd_gen_image_ltx_add_end(std::vector<int32_t> pos[3], int n_frames) {
    const size_t n = std::count(pos[0].begin(), pos[0].end(), 0);
    for (int i = 0; i < 3; i++) {
        const std::vector<int32_t> first(pos[i].begin(), pos[i].begin() + n);
        pos[i].insert(pos[i].begin() + n, first.begin(), first.end());
    }
    std::fill_n(pos[0].begin() + n, n, -(n_frames - 1)); // below 0: a frame of the clip, not of the latent
}

std::vector<float> mtmd_gen_image_ltx_places(const std::vector<int32_t> pos[3]) {
    std::vector<float> res;
    res.reserve(3 * pos[0].size());
    auto second = [](int frame) { return std::max(0.0f, (float) (frame * 8 + 1 - 8)) / 24.0f; }; // shortcut: 24 frames a second, the rate the model is best at; ask for it when clips have another one
    for (size_t i = 0; i < pos[0].size(); i++) { // the middle of each cell, from -1 at the start to 1 at 20 seconds or 2048 pixels
        res.push_back((pos[0][i] < 0 ? (0.5f - pos[0][i]) / 24.0f : 0.5f * (second(pos[0][i]) + second(pos[0][i] + 1))) / 20.0f * 2.0f - 1.0f);
        res.push_back((pos[1][i] * 32 + 16.0f) / 2048.0f * 2.0f - 1.0f);
        res.push_back((pos[2][i] * 32 + 16.0f) / 2048.0f * 2.0f - 1.0f);
    }
    return res;
}

std::vector<float> mtmd_gen_image_ltx_freqs(int n_dims, int width) {
    const int n = width / 2, n_freq = n / n_dims, n_still = n - n_freq * n_dims; // the first values stay as they are
    std::vector<float> res((size_t) n_dims * n, 0.0f);
    for (int i = 0; i < n_freq; i++) {
        for (int d = 0; d < n_dims; d++) {
            res[(size_t) (n_still + i * n_dims + d) * n_dims + d] = (float) (std::exp(std::log(10000.0) * i / (n_freq - 1)) * 1.5707963267948966);
        }
    }
    return res;
}

int mtmd_gen_image_h3_latent_frames(int n_frames) {
    return (n_frames - 5) / 17 * 5 + 2;
}

int mtmd_gen_image_ltx_sound_rows(int n_frames) {
    return (n_frames * 25 + 23) / 24;
}

std::vector<float> mtmd_gen_image_ltx_sound_places(int n_rows) {
    std::vector<float> res;
    auto second = [](int row) { return std::max(0, row * 4 + 1 - 4) / 100.0f; }; // a row is 4 times of 10 ms, the first one only its last
    for (int i = 0; i < n_rows; i++) {
        res.insert(res.end(), { 0.5f * (second(i) + second(i + 1)) / 20.0f * 2.0f - 1.0f, 0.0f, 0.0f });
    }
    return res;
}

std::vector<float> mtmd_gen_image_ltx_time_freqs(int width) {
    const auto f = mtmd_gen_image_ltx_freqs(1, width);
    std::vector<float> res(3 * f.size(), 0.0f);
    for (size_t i = 0; i < f.size(); i++) {
        res[3 * i] = f[i];
    }
    return res;
}

std::vector<float> mtmd_gen_image_ltx_sound_pack(const std::vector<float> & planes) {
    static constexpr size_t n = mtmd_gen_image_ltx_sound_values, n_tones = mtmd_gen_image_ltx_sound_tones, n_channels = n / n_tones;
    const size_t n_rows = planes.size() / n;
    std::vector<float> res(planes.size());
    for (size_t c = 0; c < n_channels; c++) {
        for (size_t i = 0; i < n_rows; i++) {
            std::copy_n(planes.begin() + (c * n_rows + i) * n_tones, n_tones, res.begin() + (i * n_channels + c) * n_tones);
        }
    }
    return res;
}

// a sinc under a Hann window, 6 of its waves to each side
std::vector<float> mtmd_gen_image_hann_up(int ratio) {
    static constexpr int side = 7, n = 2 * side + 1;
    static constexpr double pi = 3.14159265358979323846, rolloff = 0.99, n_waves = 6.0;
    std::vector<float> res((size_t) n * ratio);
    for (int p = 0; p < ratio; p++) {
        for (int j = 0; j < n; j++) { // the new value ratio * t + p reads the old one t + j - side
            const double t = ((double) p / ratio - (j - side)) * rolloff;
            const double window = std::abs(t) < n_waves ? std::pow(std::cos(t * pi / n_waves / 2.0), 2) : 0.0;
            res[p * n + j] = (float) ((t == 0.0 ? 1.0 : std::sin(pi * t) / (pi * t)) * window * rolloff);
        }
    }
    return res;
}

int mtmd_gen_image_h3_sound_steps(int n_frames) {
    return std::max(1, (int) std::lround(n_frames * 40.0 / 24.0));
}

float mtmd_gen_image_h3_sound_level(float sigma) {
    const float base = sigma / (12.0f + sigma * (1.0f - 12.0f));
    return 3.0f * base / (1.0f + 2.0f * base);
}

std::vector<float> mtmd_gen_image_h3_places(int n_text, bool given, int n_sound_steps, int n_latent_frames, int rows, int cols) {
    std::vector<float> at[3];
    auto add = [&](float time, float row, float col) {
        at[0].push_back(time);
        at[1].push_back(row);
        at[2].push_back(col);
    };
    // the middle of a picture is 16 at each size, and its area is the same
    const float side = std::sqrt((float) rows * cols);
    auto place = [&](int i, int n) { return (i / side + (1.0f - n / side) * 0.5f) * 32.0f; };
    auto frame = [&](float time) {
        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < cols; x++) {
                add(time, place(y, rows), place(x, cols));
            }
        }
    };
    for (int i = 0; i < n_text; i++) {
        add((float) i, 0.0f, 0.0f);
    }
    if (given) {
        frame((float) n_text);
    }
    for (int channel = 0; channel < 2; channel++) { // at the left and the right side of the picture
        for (int i = 0; i < n_sound_steps; i++) {
            add((float) (n_text + i), 0.0f, place(channel == 0 ? 0 : cols - 1, cols));
        }
    }
    float time = (float) n_text;
    for (int t = 0; t < n_latent_frames; t++) {
        frame(time);
        time += (t % 5 == 0 ? 1 : 4) * 5.0f / 3.0f; // frames of this latent one, in steps of the sound
    }
    std::vector<float> res = std::move(at[0]);
    res.insert(res.end(), at[1].begin(), at[1].end());
    res.insert(res.end(), at[2].begin(), at[2].end());
    return res;
}

std::vector<float> mtmd_gen_image_h3_heads(float sigma, float next) {
    const auto & s = mtmd_gen_image_h3_levels;
    auto nearest = [&](float x) { return (int) (std::min_element(std::begin(s), std::end(s), [&](float a, float b) { return std::abs(a - x) < std::abs(b - x); }) - std::begin(s)); };
    const int from = std::min(nearest(sigma), 5), to = std::max(nearest(next), from + 1);
    std::vector<float> res(6, 0.0f);
    res[0] = 1.0f; // the others hold what they add to it
    for (int i = std::max(from, 1); i < to; i++) {
        res[i] = (s[i] - s[i + 1]) / (s[from] - s[to]);
    }
    return res;
}

std::vector<float> mtmd_gen_image_h3_curve(const std::vector<float> & times, int n_grid) {
    std::vector<float> res(times.size() * n_grid, 0.0f);
    for (size_t i = 0; i < times.size(); i++) {
        const float at = std::min(std::max(times[i], 0.0f), 1.0f) * (n_grid - 1);
        const int   k  = std::min((int) at, n_grid - 2);
        res[i * n_grid + k]     = 1.0f - (at - k);
        res[i * n_grid + k + 1] = at - k;
    }
    return res;
}

void mtmd_gen_image_h3_sound_in(std::vector<float> & x, size_t n, float sigma) {
    for (size_t i = 0; i < n; i++) {
        x[i] /= 4.0f - 3.0f * sigma; // level of the clip / level of the sound
    }
}

void mtmd_gen_image_h3_sound_out(std::vector<float> & v, const std::vector<float> & x, size_t n, float sigma) {
    const float a = 1.0f + 3.0f * mtmd_gen_image_h3_sound_level(sigma);
    for (size_t i = 0; i < n; i++) {
        v[i] = a * v[i] - 3.0f * x[i];
    }
}

std::vector<float> mtmd_gen_image_h3_up(const std::vector<float> & filter) {
    std::vector<float> res(14, 0.0f);
    for (int j = 0; j < 7; j++) {
        for (int p = 0; p < 2; p++) {
            const int k = 11 + p - 2 * j; // the new value 2 * t + p reads the old one t + j - 3
            res[p * 7 + j] = k >= 0 && k < 12 ? 2.0f * filter[k] : 0.0f; // twice: every other value it goes over is a zero
        }
    }
    return res;
}

std::vector<float> mtmd_gen_image_h3_angles(int w, int h, int n_frames, bool in_time) {
    constexpr int n = 8;
    std::vector<float> res((size_t) (in_time ? 3 : 2) * n * (w * h * n_frames + 5), 0.0f), speeds(n);
    for (int i = 0; i < n; i++) {
        speeds[i] = std::pow(100.0f, -2.0f * i / (2 * n));
    }
    size_t at = 0;
    for (int i = 0; i < w * h * n_frames; i++) {
        const int   of[3] = { i / (w * h), i / w % h, i % w }, all[3] = { n_frames, h, w };
        for (int k = in_time ? 0 : 1; k < 3; k++) {
            const float place = (2.0f * (of[k] + 0.5f) / all[k] - 1.0f) * 6.28318530717958647692f;
            for (int j = 0; j < n; j++) {
                res[at++] = place * speeds[j];
            }
        }
    }
    return res;
}

float mtmd_gen_image_h3_share(int i, int n, int before, int after) {
    auto rise = [](float t) { return t * t * t * (t * (6.0f * t - 15.0f) + 10.0f); };
    return (i < before ? rise((float) i / before) : 1.0f) * (n - i < after ? rise((float) (n - i) / after) : 1.0f);
}

std::vector<int> mtmd_gen_image_h3_tiles(int n, int tile) {
    if (n <= tile) {
        return { 0 };
    }
    const int    more   = n - tile, least = 1 + (more - 1) / (tile - 1), most = std::max(1, 2 * more / tile);
    const double wanted = more / (0.75 * tile);
    auto miss = [&](int k) { return std::fabs(1.0 / k - 1.0 / wanted); };
    const int low = std::min(std::max((int) std::floor(wanted), least), most), high = std::min(std::max((int) std::ceil(wanted), least), most);
    const int k = miss(high) < miss(low) ? high : low;
    std::vector<int> res;
    for (int i = 0; i <= k; i++) {
        res.push_back(i * more / k);
    }
    return res;
}

void mtmd_gen_image_video_positions(int n_frames, int rows, int cols, std::vector<int32_t> pos[3]) {
    for (int t = 0; t < n_frames; t++) {
        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < cols; x++) {
                pos[0].push_back(t);
                pos[1].push_back(y);
                pos[2].push_back(x);
            }
        }
    }
}

std::vector<float> mtmd_gen_image_join(const std::vector<float> & a, int n_a, const std::vector<float> & b, int n_b) {
    GGML_ASSERT(a.size() / n_a == b.size() / n_b);
    std::vector<float> res;
    res.reserve(a.size() + b.size());
    for (size_t i = 0; i < a.size() / n_a; i++) {
        res.insert(res.end(), a.begin() + i * n_a, a.begin() + (i + 1) * n_a);
        res.insert(res.end(), b.begin() + i * n_b, b.begin() + (i + 1) * n_b);
    }
    return res;
}

const std::vector<mtmd_gen_image_part> & mtmd_gen_image_parts() {
    static const std::vector<mtmd_gen_image_part> parts = {
        { "VAE encoder", 1, { "v.gen.vae.encoder.", "v.gen.vae.quant_conv.",      "v.gen.vae.latent_" } },
        { "network for high noise", 2, { "v.gen.dit_high." } }, // only some models have it
        { "network",     2, { "v.gen.dit." } },
        { "VAE decoder", 1, { "v.gen.vae.decoder.", "v.gen.vae.post_quant_conv.", "v.gen.vae.latent_" } },
        { "text encoder", 1, { "v.gen.text." } }, // only some models have it
        { "sound decoder", 1, { "v.gen.sound." } }, // only some models have it
        // of a 3D object
        { "picture encoder",        1, { "v.gen.eye." } },
        { "network of the places",  2, { "v.gen.flow_places." } },
        { "network of the rough shape", 2, { "v.gen.flow_shape_low." } },
        { "network of the shape",   2, { "v.gen.flow_shape." } },
        { "network of the colours", 2, { "v.gen.flow_looks." } },
        { "decoder of the places",  1, { "v.gen.voxels_structure." } },
        { "decoder of the shape",   1, { "v.gen.voxels_shape." } },
        { "decoder of the colours", 1, { "v.gen.voxels_looks." } },
        { "background remover",     1, { "v.gen.cutter.", "v.gen.cutter_1." } }, // may be missing
        { "network of the thing",   2, { "v.gen.flow_idol." } },
        { "decoder of the points",  1, { "v.gen.idol_points." } },
        { "decoder of the Gaussians", 1, { "v.gen.idol_splats." } },
        { "picture encoder of FLiTo", 1, { "v.gen.flito_eye." } },
        { "network of FLiTo",       1, { "v.gen.flito_flow." } },
        { "rough decoder of FLiTo", 1, { "v.gen.flito_coarse." } },
        { "Gaussian decoder of FLiTo", 1, { "v.gen.flito_splats." } },
        { "picture encoder of VecShape", 1, { "v.gen.vec_eye." } },
        { "network of VecShape",    2, { "v.gen.vec_flow." } },
        { "decoder of VecShape",    1, { "v.gen.vec_decoder." } },
        { "network of Direct3D at 512",  2, { "v.gen.fine_512." } },
        { "network of Direct3D at 1024", 2, { "v.gen.fine_1024." } },
        { "colour network of Direct3D",  2, { "v.gen.fine_looks." } },
        { "distances of MoGe-3",         1, { "v.gen.moge." } },
        { "distances and cameras of VGGT-Omega", 1, { "v.gen.vggt." } },
        { "bones of SkinTokens",         1, { "v.gen.bones." } },
        { "coarse network of Kandinsky3D", 2, { "v.gen.kan_flow_low." } },
        { "finer network of Kandinsky3D",  2, { "v.gen.kan_flow." } },
        { "coarse decoder of Kandinsky3D", 1, { "v.gen.kan_mesh_low." } },
        { "finer decoder of Kandinsky3D",  1, { "v.gen.kan_mesh." } },
        { "colour network of Kandinsky3D", 2, { "v.gen.kan_paint." } }, // may be missing
        { "picture encoder of Hunyuan3D's colours", 1, { "v.gen.hy_eye." } }, // these three too
        { "network of Hunyuan3D that reads the picture", 1, { "v.gen.hy_paint.unet_dual." } },
        { "colour network of Hunyuan3D", 2, { "v.gen.hy_paint.unet." } },
        { "finder of GEM-X",             1, { "v.gen.body_finder." } },
        { "points of GEM-X",             1, { "v.gen.body_points." } },
        { "motion of GEM-X",             1, { "v.gen.body_motion." } },
        { "network of HY-Motion",        1, { "v.gen.told." } },
        { "bones of UniRig",             1, { "v.gen.rig_bones." } },
        { "skin of UniRig",              1, { "v.gen.rig_skin." } },
        { "points of AnimateAnyMesh",    1, { "v.gen.aam_mesh." } },
        { "network of AnimateAnyMesh",   1, { "v.gen.aam_flow." } },
    };
    return parts;
}

//
// mtmd_gen_image_runner
//

mtmd_gen_image_runner::mtmd_gen_image_runner(const mtmd_model & model, mtmd_backends & backends, int n_threads)
        : model(model), backends(backends), n_threads(n_threads), card(backends), stages(card) {
    for (ggml_backend_t b : backends.ptrs) {
        mtmd_no_recording(b);
        // a product with a weight in RAM is computed on the card whatever its number of rows is: the sound of a clip of one second has 27, and the usual limit of 32 took it to the CPU
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (auto fn = reg ? (void (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_offload_min_fork") : nullptr) { fn(1); }
    }
    if (is_upscaler() && !is_supir()) { // no picture from noise and text: only upscale() runs
        n_channels = is_kandinsky_sr() || is_seedvr2() ? 16 : 48;
        n_colors = 3;
        n_vae_patch = n_patch = 1;
        n_time = is_seedvr2() ? 4 : 1;
        n_downscale = is_kandinsky_sr() || is_seedvr2() ? 8 : is_hat() ? 1 : 16;
        n_seen = 0;
        two_networks = false;
        return;
    }
    if (is_object()) {
        n_channels = n_colors = 3;
        n_vae_patch = n_patch = n_time = n_downscale = 1;
        if (is_idol()) { n_channels = mtmd_graph_idol::n_fine_values; n_downscale = 16; n_colors = 3; } // its second encoder is that of a picture model
        if (is_kandinsky3d_coloured()) { n_channels = mtmd_graph_kandinsky3d_colours::n_values / 2; n_downscale = 16; }
        if (is_hunyuan3d_coloured()) { n_channels = mtmd_graph_hunyuan3d_colours::n_values; n_downscale = 8; }
        n_seen = 0;
        two_networks = false;
        return;
    }
    if (is_music()) {
        n_channels = is_ace() ? mtmd_graph_ace::n_latent : mtmd_graph_stable_audio::n_latent;
        n_colors = 3;
        n_vae_patch = n_patch = n_time = n_downscale = 1;
        n_seen = 0;
        two_networks = false;
        return;
    }
    const auto vae = make_vae(model.cbx_tensors, nullptr);
    n_channels   = vae->n_channels();
    n_colors     = vae->n_colors();
    n_vae_patch  = vae->n_patch();
    n_downscale  = vae->n_downscale();
    vae_by_cells = vae->by_cells();
    n_time        = vae->n_time();
    n_group       = vae->n_group();
    n_group_ahead = vae->n_ahead();
    n_patch     = 1;
    n_seen      = 0;
    if (is_ltx()) {
        // a token is a latent cell
    } else if (is_magi()) {
        // a row is a latent cell
    } else if (is_h3()) {
        n_patch = 2;
    } else if (is_video()) {
        n_patch = (int) std::lround(std::sqrt(model.cbx_tensors.at("v.gen.dit.head.head.weight")->ne[1] / (double) n_channels));
        n_seen  = (int) model.cbx_tensors.at("v.gen.dit.patch_embedding.weight")->ne[0] / (n_patch * n_patch) - n_channels;
    } else if (is_krea()) {
        n_patch = (int) std::lround(std::sqrt(model.cbx_tensors.at("v.gen.dit.first.weight")->ne[0] / (double) n_channels));
    } else if (is_z_image()) {
        n_patch = (int) std::lround(std::sqrt(model.cbx_tensors.at("v.gen.dit.x_embedder.weight")->ne[0] / (double) n_channels));
    }
    two_networks = model.cbx_tensors.count("v.gen.dit_high.patch_embedding.weight") > 0;
}

bool mtmd_gen_image_runner::compute(const std::function<ggml_cgraph * ()> & build, const inputs & inp, std::vector<float> & out, bool & no_room,
        const std::string & as, std::vector<std::pair<std::string, std::vector<float>>> * more, void * out_at) {
    no_room = false;
    GGML_ASSERT(!out_at || (!split && !lanes));
    auto read_more = [&](ggml_cgraph * gf) {
        for (size_t i = 0; more && i < more->size(); i++) {
            auto & [name, v] = (*more)[i];
            ggml_tensor * t = ggml_graph_get_tensor(gf, name.c_str());
            GGML_ASSERT(t != nullptr && (v.empty() || ggml_nbytes(t) == v.size() * sizeof(float)));
            v.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        }
    };
    if (split) {
        ggml_cgraph * gf = split->cut(build, as);
        if (!gf) {
            no_room = true;
            return false;
        }
        for (const auto & [name, data] : inp) {
            ggml_tensor * t = ggml_graph_get_tensor(gf, name.c_str());
            GGML_ASSERT(t != nullptr && ggml_nbytes(t) == data.second);
            ggml_backend_tensor_set(t, data.first, 0, data.second);
        }
        if (!split->run()) {
            LOG_ERR("%s: the matrix split failed\n", __func__);
            return false;
        }
        ggml_tensor * t = ggml_graph_get_tensor(gf, "out");
        out.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
        return true;
    }
    if (lanes) {
        ggml_cgraph * gf = lanes->alloc(build, as);
        if (!gf) {
            no_room = true;
            return false;
        }
        for (const auto & [name, data] : inp) {
            ggml_tensor * t = ggml_graph_get_tensor(gf, name.c_str());
            GGML_ASSERT(t != nullptr && ggml_nbytes(t) == data.second);
            ggml_backend_tensor_set(t, data.first, 0, data.second);
        }
        const auto status = mtmd_compute(lanes->get_sched(), gf);
        no_room = status == GGML_STATUS_ALLOC_FAILED;
        if (status == GGML_STATUS_SUCCESS) {
            ggml_tensor * t = ggml_graph_get_tensor(gf, "out");
            out.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
        }
        if (status != GGML_STATUS_SUCCESS) {
            lanes->done();
        }
        if (status == GGML_STATUS_SUCCESS) {
            read_more(gf);
        }
        return status == GGML_STATUS_SUCCESS;
    }
    if (card.on_cpu && !sched_cpu) {
        sched_cpu.reset(ggml_backend_sched_new(&backends.backend_cpu, nullptr, 1, model.max_nodes, false, false));
    }
    ggml_backend_sched_t sched = card.on_cpu ? sched_cpu.get() : backends.sched.get();
    const bool keep = !as.empty() && !card.on_cpu && card.layered();
    struct at_end { mtmd_gen_image_runner * r; ~at_end() { if (r) { r->unplace(); } } } end = { this }; // unless it ran and stays
    ggml_cgraph * gf = nullptr;
    if (keep && as == placed_as && !ggml_backend_sched_dense_known_fork(sched)) {
        gf = placed_gf;
    } else {
        unplace();
        ggml_backend_sched_reset(sched);
        placed = std::make_unique<mtmd_pool_lease>();
        if (card.on_cpu) {
            gf = build();
            gf = ggml_backend_sched_alloc_graph(sched, gf) ? gf : nullptr;
        } else {
            gf = backends.alloc_graph(build, *placed);
        }
    }
    if (!gf) {
        LOG_ERR("%s: failed to allocate compute graph\n", __func__);
        return false;
    }
    if (card.pooled() && (card.layered() || stages.held_bytes() > 0) && !placed->dev) {
        no_room = true;
        ggml_backend_sched_reset(sched); // the graph reads tensors that lose their place
        return false;
    }
    for (const auto & [name, data] : inp) {
        ggml_tensor * t = ggml_graph_get_tensor(gf, name.c_str());
        if (!t || ggml_nbytes(t) != data.second) { GGML_ABORT("input %s: %zu bytes given, the network has %zu", name.c_str(), data.second, t ? ggml_nbytes(t) : 0); }
        if (name == "inp_text" && text_lies && text_lies == text_now && as == placed_as) {
            continue; // of an earlier step
        }
        ggml_backend_tensor_set(t, data.first, 0, data.second);
    }
    mtmd_backend_cpu_set_n_threads(backends.backend_cpu, n_threads);
    const auto status = mtmd_compute(sched, gf);
    if (status == GGML_STATUS_ALLOC_FAILED && card.layered() && !card.on_cpu) {
        LOG_WRN("%s: an operation found no scratch memory on the card, a smaller way is tried\n", __func__);
        no_room = true;
        return false;
    }
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }
    ggml_tensor * t = ggml_graph_get_tensor(gf, "out");
    if (!out_at) { out.resize(ggml_nelements(t)); }
    ggml_backend_tensor_get(t, out_at ? out_at : out.data(), 0, ggml_nbytes(t));
    read_more(gf);
    if (keep) {
        placed_as = as;
        placed_gf = gf;
        text_lies = text_now;
        end.r     = nullptr;
    }
    return true;
}

double mtmd_step_reuse_allowed(int n_steps) {
    if (n_steps < 10) {
        return 0.0; // too few to find two that are alike: a clip of 4 steps reused nothing
    }
    const char * o = llama_moe_get_opt("stepreuse");
    return o ? std::max(0.0, atof(o) / 100.0) : 0.10; // Qwen-Image-2.1, 20 steps: 10 % is a good picture (28 dB from every step computed), 20 % a broken one
}

template <typename T>
static std::pair<const void *, size_t> bytes_of(const std::vector<T> & v) {
    return { v.data(), v.size() * sizeof(T) };
}

bool mtmd_gen_image_runner::run_vae(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<float> & inp, std::vector<float> & out) {
    std::vector<std::vector<float>> outs;
    if (!run_vae(encode, width, height, groups, { &inp }, outs)) { return false; }
    out = std::move(outs[0]);
    return true;
}

bool mtmd_gen_image_runner::run_vae(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<const std::vector<float> *> & inps, std::vector<std::vector<float>> & outs) {
    bool no_room = true, ok = false;
    const bool by_two = is_seedvr2(); // its graphs can hold two clips, or two tiles of one, each on a GPU of its own
    if (inps.size() > 1) {
        ok = run_clips(encode, width, height, groups, inps, outs, /* cpu */ false, no_room, nullptr, /* only_pair */ true);
    }

    // cells of the latent and of the pixels; a pixel cell holds n_vae_patch x n_vae_patch pixels
    const int lw = width / n_downscale, lh = height / n_downscale, k = n_downscale / n_vae_patch;
    const int n_pixel = n_colors * n_vae_patch * n_vae_patch;
    const int n_in = std::accumulate(groups.begin(), groups.end(), 0), n_latent_frames = encode ? latent_frames(n_in) : n_in, n_pixel_frames = encode ? n_in : 1 + (n_in - 1) * n_time;
    // f(index in the whole, index in the tile, column and row in the tile): pixels lie plane by plane in a frame, latents cell by cell
    auto each = [&](bool pixels, int tw, int th, int x0, int y0, auto && f) {
        const size_t s = pixels ? k : 1, n_c = pixels ? n_pixel : n_channels, n_f = pixels ? n_pixel_frames : n_latent_frames;
        const size_t w = lw * s, n = w * lh * s, w1 = tw * s, h1 = th * s, n1 = w1 * h1;
        for (size_t t = 0; t < n_f; t++) {
            for (size_t y = 0; y < h1; y++) {
                for (size_t x = 0; x < w1; x++) {
                    const size_t big = (y0 * s + y) * w + x0 * s + x, tile_at = y * w1 + x;
                    for (size_t c = 0; c < n_c; c++) {
                        f(pixels ? (t * n_c + c) * n + big : (t * n + big) * n_c + c, pixels ? (t * n_c + c) * n1 + tile_at : (t * n1 + tile_at) * n_c + c, (int) x, (int) y);
                    }
                }
            }
        }
    };
    const size_t n_cell_in  = encode ? (size_t) k * k * n_pixel * n_pixel_frames : (size_t) n_channels * n_latent_frames; // values of all frames per latent cell
    const size_t n_cell_out = encode ? (size_t) n_channels * n_latent_frames : (size_t) k * k * n_pixel * n_pixel_frames;
    const int so = encode ? 1 : k;
    auto in_tiles = [&](int tw, int th, bool only_pair) {
        const int ox = tw / 4, oy = th / 4;
        struct piece { size_t clip; int x, y; };
        std::vector<piece> pieces; // all tiles of all clips are alike: two at once where there are two GPUs
        for (size_t i = 0; i < inps.size(); i++) {
            for (int y0 : mtmd_gen_image_tiles(lh, th, oy)) { for (int x0 : mtmd_gen_image_tiles(lw, tw, ox)) { pieces.push_back({ i, x0, y0 }); } }
        }
        std::vector<std::vector<float>> sums(inps.size()), shares(inps.size());
        const size_t n_at_once = by_two ? 2 : 1;
        ok      = true;
        no_room = false;
        for (size_t p = 0; ok && p < pieces.size(); p += n_at_once) {
            const size_t n_now = std::min(n_at_once, pieces.size() - p);
            std::vector<std::vector<float>> parts_in(n_now, std::vector<float>(n_cell_in * tw * th)), parts_out;
            std::vector<const std::vector<float> *> given;
            for (size_t j = 0; j < n_now; j++) {
                const auto & at = pieces[p + j];
                each(encode, tw, th, at.x, at.y, [&](size_t big, size_t tile_at, int, int) { parts_in[j][tile_at] = (*inps[at.clip])[big]; });
                given.push_back(&parts_in[j]);
            }
            ok = run_clips(encode, tw * n_downscale, th * n_downscale, groups, given, parts_out, /* cpu */ false, no_room, nullptr, only_pair && n_now > 1);
            for (size_t j = 0; ok && j < n_now; j++) {
                const auto & at = pieces[p + j];
                auto & sum = sums[at.clip], & share = shares[at.clip];
                sum.resize(n_cell_out * lw * lh, 0.0f);
                share.resize(sum.size(), 0.0f);
                each(!encode, tw, th, at.x, at.y, [&](size_t big, size_t tile_at, int x, int y) {
                    const float s = mtmd_gen_image_tile_share(lw * so, tw * so, ox * so, at.x * so, x) * mtmd_gen_image_tile_share(lh * so, th * so, oy * so, at.y * so, y);
                    sum[big]   += s * parts_out[j][tile_at];
                    share[big] += s;
                });
            }
        }
        if (ok) {
            for (size_t c = 0; c < sums.size(); c++) {
                for (size_t i = 0; i < sums[c].size(); i++) { sums[c][i] /= shares[c][i]; }
            }
            outs = std::move(sums);
            LOG_WRN("%s: SLOW: the card has no room for the %s in one piece, it ran in tiles of %d x %d pixels\n", __func__,
                    mtmd_gen_image_parts()[encode ? ENCODER : DECODER].name, tw * n_downscale, th * n_downscale);
        }
    };
    const auto ways = mtmd_gen_image_tile_ways(lw, lh);
    for (size_t i = 0; by_two && no_room && i < ways.size(); i++) { // tiles that two GPUs take at once, as long as their borders cost less than the second GPU gives
        const auto [tw, th] = ways[i];
        if (mtmd_gen_image_tiles(lw, tw, tw / 4).size() * tw * mtmd_gen_image_tiles(lh, th, th / 4).size() * th >= (size_t) 2 * lw * lh) { break; } // the ways are sorted by it
        in_tiles(tw, th, true);
    }
    if (no_room) {
        ok = run_clips(encode, width, height, groups, inps, outs, /* cpu */ false, no_room);
    }
    for (size_t i = 0; no_room && i < ways.size(); i++) { in_tiles(ways[i].w, ways[i].h, false); }
    return no_room ? run_clips(encode, width, height, groups, inps, outs, /* cpu */ true, no_room) : ok;
}

bool mtmd_gen_image_runner::run_groups(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<float> & inp, std::vector<float> & out, bool cpu, bool & no_room,
        const std::function<void(size_t i_group, const std::vector<float> & part)> & each) {
    std::vector<std::vector<float>> outs;
    const bool ok = run_clips(encode, width, height, groups, { &inp }, outs, cpu, no_room, each);
    if (ok) { out = std::move(outs[0]); }
    return ok;
}

bool mtmd_gen_image_runner::run_clips(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<const std::vector<float> *> & inps, std::vector<std::vector<float>> & outs, bool cpu, bool & no_room,
        const std::function<void(size_t i_group, const std::vector<float> & part)> & each, bool only_pair) {
    int n_frames = 0;
    for (int n : groups) {
        n_frames += n;
    }
    const size_t n_frame = inps[0]->size() / n_frames; // values of an input frame
    const int    n_ahead = encode ? 0 : n_group_ahead;
    auto ahead = [=](size_t i) { return i + 1 < groups.size() ? n_ahead : 0; };
    auto group = [=](size_t i, int n_clips = 1) { return [=]() { return build_vae(encode, width, height, groups[i] + ahead(i), i == 0 || is_kandinsky_sr(), ahead(i), n_clips); }; };

    running next;
    next.part  = encode ? ENCODER : DECODER;
    next.cells = std::max(width, height) / n_downscale;
    next.shape = std::to_string(width) + " x " + std::to_string(height) + ", " + std::to_string(groups.back()) + (groups.size() > 1 ? " in each group" : " alone") + (sees_noise ? ", poor" : "") + (inps.size() > 1 ? ", clips" : "");
    next.graphs.push_back(group(0));
    const auto angles = is_h3() ? mtmd_gen_image_h3_angles(width / n_downscale, height / n_downscale, groups[0], !is_h3_image()) : std::vector<float>();
    if (groups.size() > 1 && !is_h3() && !is_kandinsky_sr()) { // their groups know nothing of each other
        // without room for the weights of the VAE beside the history they are copied for each group
        // before the frames are cut into tiles the history goes to RAM: the overlap of the tiles costs more than one read and one write of it per group.
        // --moe media-kept=ram|card: only there
        next.choices   = { { true, true }, { false, true }, { true, true, 1, false, false, /* kept_ram */ true } };
        if (const char * o = llama_moe_get_opt("media-kept")) {
            const bool ram = std::string(o) == "ram";
            next.choices.erase(std::remove_if(next.choices.begin(), next.choices.end(), [&](const choice & c) { return c.kept_ram != ram; }), next.choices.end());
        }
        if (cpu) {
            next.choices = { { false, true, 1, true } };
        }
        next.graphs.push_back(group(groups.size() - 1));
        if (n_ahead > 0 && groups.size() > 2) {
            next.graphs.push_back(group(1));
        }
        next.make_kept = [=](ggml_context * ctx) {
            // a graph that is not run creates the history
            history.ctx = { ctx };
            group(groups.size() - 1)();
            history.ctx.clear();
        };
    } else {
        next.choices = { { true, false }, { false, false } };
        if (cpu) {
            next.choices = { { false, false, 1, true } };
        }
    }

    if (inps.size() > 1 && !cpu && is_seedvr2()) { // the graphs of the others do not know two clips yet
        next.pair       = group(groups.size() - 1, 2);
        next.pair_rows  = 1;
        next.pair_apart = true;
        next.pair_keeps = (bool) next.make_kept;
    }
    if (only_pair) { next.choices.clear(); }

    for (bool there = enter(std::move(next)); there; there = enter_smaller()) {
        outs.assign(inps.size(), {});
        bool ok = true;
        const int n_now = lanes && inps.size() > 1 ? 2 : 1;
        for (size_t c = 0; ok && c < inps.size(); c += n_now) {
            const size_t other = std::min(c + 1, inps.size() - 1); // without a partner the last one is computed twice
            for (const auto & [name, t] : history.frames) {
                ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
            }
            size_t i_frame = 0;
            for (size_t i = 0; ok && i < groups.size(); i++) {
                std::vector<float> part;
                const std::string name = encode ? "inp_pixels" : "inp_latent";
                const size_t n_bytes = (groups[i] + ahead(i)) * n_frame * sizeof(float);
                inputs of = { { name, { inps[c]->data() + i_frame * n_frame, n_bytes } } };
                std::vector<std::pair<std::string, std::vector<float>>> second;
                if (n_now > 1) {
                    of.push_back({ name + "_1", { inps[other]->data() + i_frame * n_frame, n_bytes } });
                    second.push_back({ "out_1", {} });
                }
                if (is_h3()) {
                    of.push_back({ "inp_angle", bytes_of(angles) });
                }
                ok = compute(group(i, n_now), of, part, no_room,
                    i == 0 || groups[i] != groups[1] || ahead(i) != ahead(1) ? "" : "a group of frames", &second); // the later ones are alike: one graph for them
                i_frame += groups[i];
                if (each) {
                    if (ok) {
                        each(i, part);
                    }
                    continue;
                }
                auto put = [&](std::vector<float> & out, const std::vector<float> & part) {
                    if (i == 1) { out.reserve(out.size() + (groups.size() - 1) * part.size()); } // all later groups are of this size
                    out.insert(out.end(), part.begin(), part.end());
                };
                put(outs[c], part);
                if (ok && n_now > 1 && other != c) { put(outs[other], second[0].second); }
            }
        }
        if (!no_room) {
            leave();
            return ok;
        }
    }
    no_room = !cpu;
    return false;
}

bool mtmd_gen_image_runner::encode_text_ming(const std::string & prompt, std::vector<float> & rows) {
    const auto tokens = mtmd_gen_image_ming_tokens(model.parts->tokenizer_json, (int) model.cbx_tensors.at("v.gen.text.thinker.embed_tokens.weight")->ne[1], prompt);
    const auto given  = mtmd_gen_image_ming_places(tokens);
    const int  n_prompt = (int) tokens.size(), n = (int) given.tokens.size();
    std::vector<int32_t> place(mtmd_graph_ming_text::n_asked);
    std::iota(place.begin(), place.end(), 0);
    std::vector<ggml_fp16_t> mask((size_t) n * n, ggml_fp32_to_fp16(0.0f));
    for (int q = 0; q < n; q++) {
        std::fill(mask.begin() + (size_t) q * n + q + 1, mask.begin() + (size_t) (q + 1) * n, ggml_fp32_to_fp16(-INFINITY));
    }
    return run_text(std::to_string(n_prompt) + " tokens", [&]() {
        auto g = std::make_unique<mtmd_graph_ming_text>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build(n_prompt);
        graph = std::move(g);
        return gf;
    }, { { "inp_tokens", bytes_of(given.tokens) }, { "inp_cos", bytes_of(given.cos) }, { "inp_sin", bytes_of(given.sin) }, { "inp_mask", bytes_of(mask) }, { "inp_place", bytes_of(place) } }, rows);
}

bool mtmd_gen_image_runner::encode_text_stable_audio(const std::string & prompt, std::vector<float> & rows) {
    const auto tokens = mtmd_graph_stable_audio::tokens(model.parts->tokenizer_file, prompt);
    std::vector<int32_t> pos(tokens.size());
    std::iota(pos.begin(), pos.end(), 0);
    return run_text(std::to_string(tokens.size()) + " tokens", [&]() {
        auto g = std::make_unique<mtmd_graph_stable_audio>(model, weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build_text((int) tokens.size());
        graph = std::move(g);
        return gf;
    }, { { "inp_tokens", bytes_of(tokens) }, { "inp_pos", bytes_of(pos) } }, rows);
}

bool mtmd_gen_image_runner::encode_text(const std::string & prompt, bool negative, int width, int height, std::vector<float> & rows) {
    if (is_ming()) {
        return encode_text_ming(prompt, rows);
    }
    if (is_stable_audio()) {
        return encode_text_stable_audio(prompt, rows);
    }
    static constexpr int n = mtmd_graph_clip::n_places;
    const auto    tokens   = mtmd_gen_image_clip_tokens(prompt);
    const bool    xl       = model.cbx_tensors.count("v.gen.text.1.embeddings.token_embedding.weight") > 0;
    const auto    first    = mtmd_gen_image_clip_chunks(tokens, model.hparams.projection_dim != 1024), second = mtmd_gen_image_clip_chunks(tokens, false);
    const int     n_runs   = (int) first.size() / n;
    const int32_t end      = 1 + (int32_t) std::min<size_t>(tokens.size(), n - 2);
    const float   sizes[6] = { (float) height, (float) width, 0.0f, 0.0f, (float) height, (float) width };
    std::vector<int32_t> place(n);
    std::iota(place.begin(), place.end(), 0);
    std::vector<ggml_fp16_t> mask(n * n, ggml_fp32_to_fp16(0.0f));
    for (int q = 0; q < n; q++) {
        std::fill(mask.begin() + q * n + q + 1, mask.begin() + (q + 1) * n, ggml_fp32_to_fp16(-INFINITY));
    }
    inputs inp = { { "inp_tokens_0", bytes_of(first) }, { "inp_place", bytes_of(place) }, { "inp_mask", bytes_of(mask) } };
    if (xl) {
        inp.push_back({ "inp_tokens_1", bytes_of(second) });
        inp.push_back({ "inp_end", { &end, sizeof(end) } });
        inp.push_back({ "inp_sizes", { sizes, sizeof(sizes) } });
    }
    auto build = [&]() {
        auto g = std::make_unique<mtmd_graph_clip>(weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build(n_runs);
        graph = std::move(g);
        return gf;
    };
    if (!run_text(std::to_string(n_runs) + " runs", build, inp, rows)) {
        return false;
    }
    if (xl && negative && prompt.empty()) { // XL learned to do without a prompt with zeros in the place of its rows
        std::fill_n(rows.begin(), (size_t) n * n_runs * model.hparams.projection_dim, 0.0f);
    }
    return true;
}

bool mtmd_gen_image_runner::encode_states(const float * states, int n_tokens, int n_states, std::vector<float> & rows) {
    if (!is_ltx() || !has_sound()) {
        return encode_states_of(states, n_tokens, n_states, false, rows);
    }
    std::vector<float> sound; // what the sound reads, behind what the clip reads
    if (!encode_states_of(states, n_tokens, n_states, false, rows) || !encode_states_of(states, n_tokens, n_states, true, sound)) {
        return false;
    }
    rows.insert(rows.end(), sound.begin(), sound.end());
    return true;
}

bool mtmd_gen_image_runner::encode_music_text(const float * states, int n_text, int n_lyrics, std::vector<float> & rows) {
    std::vector<int32_t> pos(n_lyrics);
    std::iota(pos.begin(), pos.end(), 0);
    const auto mask = mtmd_graph_ace::near_rows(n_lyrics);
    return run_text(std::to_string(n_text) + " rows and " + std::to_string(n_lyrics) + " of lyrics", [&]() {
        auto g = std::make_unique<mtmd_graph_ace>(model, weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build_text(n_text, n_lyrics);
        graph = std::move(g);
        return gf;
    }, { { "inp_text", { states, sizeof(float) * model.hparams.projection_dim * (n_text + n_lyrics) } }, { "inp_pos", bytes_of(pos) }, { "inp_mask", bytes_of(mask) } }, rows);
}

bool mtmd_gen_image_runner::encode_states_of(const float * states, int n_tokens, int n_states, bool of_sound, std::vector<float> & rows) {
    std::vector<float> places(mtmd_graph_ltx::n_text);
    for (size_t i = 0; i < places.size(); i++) {
        places[i] = i / 4096.0f * 2.0f - 1.0f;
    }
    const auto freqs = mtmd_gen_image_ltx_freqs(1, of_sound ? sound_width() : model.hparams.n_embd);
    const int  n     = model.hparams.projection_dim;
    if (is_h3()) {
        return run_text(std::to_string(n_tokens) + " rows", [&]() {
            auto g = std::make_unique<mtmd_graph_h3>(model, weights);
            set_lanes(*g);
            ggml_cgraph * gf = g->build_text(n_tokens);
            graph = std::move(g);
            return gf;
        }, { { "inp_text", { states, sizeof(float) * n * n_tokens } } }, rows);
    }
    return run_text(std::to_string(n_tokens) + (of_sound ? " rows for the sound" : " rows"), [&]() {
        auto g = std::make_unique<mtmd_graph_ltx>(model, weights);
        set_lanes(*g);
        ggml_cgraph * gf = g->build_text(n_tokens, n_states, of_sound);
        graph = std::move(g);
        return gf;
    }, { { "inp_text", { states, sizeof(float) * n * n_tokens } }, { "inp_freq", bytes_of(freqs) }, { "inp_pos", bytes_of(places) } }, rows);
}

bool mtmd_gen_image_runner::run_text(const std::string & shape, const std::function<ggml_cgraph * ()> & build, const inputs & inp, std::vector<float> & rows) {
    return run_part(TEXT, shape, build, inp, rows);
}

bool mtmd_gen_image_runner::decode_sound(const std::vector<float> & x, std::vector<float> & out) {
    if (is_magi()) { // shortcut: in one piece, all frames see each other: 1 GB of graph for 5 s. For long clips: these layers once, the convolutions in parts
        const int n_frames = (int) x.size() / sound_row();
        std::vector<int32_t> pos(n_frames);
        std::iota(pos.begin(), pos.end(), 0);
        std::vector<float> both;
        if (!run_part(SOUND, std::to_string(n_frames) + " frames of sound", [&]() {
            auto g = std::make_unique<mtmd_graph_magi_sound>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = g->build(n_frames);
            graph = std::move(g);
            return gf;
        }, { { "inp_latent", bytes_of(x) }, { "inp_pos", bytes_of(pos) } }, both)) {
            return false;
        }
        out.resize(both.size());
        for (size_t i = 0; i < both.size(); i++) { out[2 * (i % (both.size() / 2)) + i / (both.size() / 2)] = both[i]; }
        return true;
    }
    if (is_music()) {
        // in parts that overlap by what a value depends on: the same sound as in one piece
        static constexpr int n_part = 128; // suspect: latent frames of a part, 5 s and about 1 GB of graph (Stable Audio: 12 s); compute it from the room of the card
        const int n_values = is_ace() ? n_channels / 2 : n_channels, n_frames = (int) (x.size() / n_values);
        const int around = is_ace() ? mtmd_graph_ace_sound(model.cbx_tensors).n_around() : mtmd_graph_stable_audio(model, model.cbx_tensors).n_around();
        const int n_each = is_ace() ? mtmd_graph_ace_sound(model.cbx_tensors).n_per_frame() : mtmd_graph_stable_audio::n_each;
        out.assign((size_t) 2 * n_frames * n_each, 0.0f);
        for (int from = 0; from < n_frames;) {
            const int a = std::max(0, from - around), b = std::min(n_frames, a + n_part), to = b == n_frames ? b : b - around;
            const std::vector<float> latent(x.begin() + (size_t) a * n_values, x.begin() + (size_t) b * n_values);
            std::vector<float> part;
            std::vector<ggml_fp16_t> mask;
            std::vector<int32_t> pos;
            inputs inp = { { "inp_latent", bytes_of(latent) } };
            if (is_stable_audio()) {
                mask = mtmd_graph_stable_audio::near_rows(b - a);
                pos.resize((size_t) std::lround(std::sqrt((double) mask.size())));
                std::iota(pos.begin(), pos.end(), 0);
                inp.push_back({ "inp_mask", bytes_of(mask) });
                inp.push_back({ "inp_pos",  bytes_of(pos) });
            }
            if (!run_part(SOUND, std::to_string(b - a) + " frames of sound", [&]() {
                if (is_stable_audio()) {
                    auto g = std::make_unique<mtmd_graph_stable_audio>(model, weights);
                    set_lanes(*g);
                    ggml_cgraph * gf = g->build_sound(b - a);
                    graph = std::move(g);
                    return gf;
                }
                auto g = std::make_unique<mtmd_graph_ace_sound>(weights);
                set_lanes(*g);
                ggml_cgraph * gf = g->build(b - a);
                graph = std::move(g);
                return gf;
            }, inp, part)) {
                return false;
            }
            for (size_t i = (size_t) from * n_each; i < (size_t) to * n_each; i++) {
                for (size_t channel = 0; channel < 2; channel++) { out[2 * i + channel] = part[channel * part.size() / 2 + i - (size_t) a * n_each]; }
            }
            from = to;
        }
        if (is_stable_audio()) {
            out.resize(std::min(out.size(), (size_t) 2 * mtmd_graph_stable_audio::rate * mtmd_graph_stable_audio::seconds_of(h3.n_frames)));
            float most = 0.0f; // the loudness of the model varies, and some sounds are beyond the range of a file
            for (float v : out) { most = std::max(most, std::fabs(v)); }
            if (most > 1e-6f) {
                for (float & v : out) { v /= most; }
            }
        }
        return true;
    }
    if (is_ltx()) { // both channels at once
        std::vector<float> both;
        const int n_rows = sound_rows();
        if (!run_part(SOUND, std::to_string(n_rows) + " rows of sound", [&]() {
            auto g = std::make_unique<mtmd_graph_ltx_sound>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = g->build(n_rows);
            graph = std::move(g);
            return gf;
        }, { { "inp_latent", bytes_of(x) } }, both)) {
            return false;
        }
        out = mtmd_gen_image_pack(both, 2);
        return true;
    }
    static constexpr size_t n = mtmd_gen_image_h3_sound_values;
    const size_t n_steps = h3.n_sound_steps, n_row = x.size() / (2 * n_steps);
    out.clear();
    for (size_t channel = 0; channel < 2; channel++) {
        std::vector<float> latent(n * n_steps), part;
        for (size_t i = 0; i < latent.size(); i++) {
            latent[i] = x[(channel * n_steps + i / n) * n_row + i % n] / 4.0f; // the sampler carries 4 times the sound
        }
        if (!run_part(SOUND, std::to_string(n_steps) + " steps of sound", [&]() {
            auto g = std::make_unique<mtmd_graph_h3_sound>(weights);
            set_lanes(*g);
            ggml_cgraph * gf = g->build((int) n_steps);
            graph = std::move(g);
            return gf;
        }, { { "inp_latent", bytes_of(latent) } }, part)) {
            return false;
        }
        out.resize(2 * part.size());
        for (size_t i = 0; i < part.size(); i++) {
            out[2 * i + channel] = part[i];
        }
    }
    return true;
}

bool mtmd_gen_image_runner::run_part(int part, const std::string & shape, const std::function<ggml_cgraph * ()> & build, const inputs & inp, std::vector<float> & rows, bool may_cpu) {
    for (bool cpu : { false, true }) {
        if (cpu && !may_cpu) { break; }
        running next;
        next.part    = part;
        next.shape   = shape;
        next.choices = { { true, false }, { false, false } };
        if (cpu) {
            next.choices = { { false, false, 1, true } };
        }
        next.graphs.push_back(build);
        for (bool there = enter(std::move(next)); there; there = enter_smaller()) {
            bool no_room = false;
            const bool ok = compute(build, inp, rows, no_room);
            if (!no_room) {
                leave();
                return ok;
            }
        }
    }
    leave();
    return false;
}

// the places and windows that a graph of the upscaler reads
struct upscale_inputs {
    std::vector<int32_t> cells, order, reads, q_pos[3], k_pos[3];
    std::vector<float>   mask;
    size_t n_tiles = 0;
    upscale_inputs(upscale_windows & windows, int w, int h, const std::vector<upscale_plane> & planes, const std::vector<int> & times) {
        const auto & made = windows.of(w, h, planes);
        for (const auto & t : made.tiles) {
            n_tiles++;
            cells.insert(cells.end(), t.cells.begin(), t.cells.end());
            reads.insert(reads.end(), t.reads.begin(), t.reads.end());
        }
        for (const auto & m : made.masks) { mask.insert(mask.end(), m.begin(), m.end()); }
        order.resize(cells.size());
        for (size_t i = 0; i < cells.size(); i++) {
            order[cells[i]] = (int32_t) i;
        }
        for (int i = 0; i < 3; i++) {
            q_pos[i] = mtmd_graph_relay_vsr::places(w, h, { times.back() }, i);
            k_pos[i] = mtmd_graph_relay_vsr::places(w, h, times, i);
        }
    }
    template <typename T> void add_to(T & inp) const {
        inp.push_back({ "inp_cells", bytes_of(cells) });
        inp.push_back({ "inp_reads", bytes_of(reads) });
        if (n_tiles > 1)    { inp.push_back({ "inp_order", bytes_of(order) }); }
        if (!mask.empty())  { inp.push_back({ "inp_mask",  bytes_of(mask) }); }
        for (int i = 0; i < 3; i++) {
            inp.push_back({ "inp_q_pos_" + std::to_string(i), bytes_of(q_pos[i]) });
            inp.push_back({ "inp_k_pos_" + std::to_string(i), bytes_of(k_pos[i]) });
        }
    }
};

bool mtmd_gen_image_runner::upscale(const uint8_t * rgba, int width, int height, int n_frames, uint64_t seed, uint8_t * out) {
    if (is_kandinsky_sr()) {
        return upscale_tiles(rgba, width, height, n_frames, out);
    }
    if (is_seedvr2()) {
        return upscale_restored(rgba, width, height, n_frames, seed, out);
    }
    if (is_hat()) {
        return upscale_plainly(rgba, width, height, n_frames, out);
    }
    if (is_supir()) {
        return upscale_drawn(rgba, width, height, n_frames, seed, out);
    }
    const int scale = upscale(), side = 16 / scale, n_values = 48; // side: pixels of the small picture along a cell of the latent
    const int pw = upscale_padded(width, scale), ph = upscale_padded(height, scale), w = pw / side, h = ph / side;
    const size_t n_cells = (size_t) w * h, n_in = (size_t) width * height * 4, n_out = n_in * scale * scale;
    const auto runs = upscale_runs(n_frames);
    auto seconds = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double t_begin = seconds();
    auto input_of = [&](int i) { return upscale_input(rgba + i * n_in, width, height, scale); };

    // a stage over all frames, again from the start when a smaller way is needed
    auto run = [&](int part, const char * what, const std::vector<std::function<ggml_cgraph * ()>> & graphs, bool keeps, const std::function<ggml_cgraph * ()> & pair, const std::function<bool(bool & no_room)> & frames) {
        for (bool cpu : { false, true }) {
            running next;
            next.part   = part;
            next.shape  = std::to_string(width) + " x " + std::to_string(height) + what;
            next.graphs = graphs;
            next.pair   = cpu ? nullptr : pair;
            next.pair_rows  = 1;
            next.pair_apart = next.pair_keeps = true;
            if (keeps) {
                next.choices   = { { true, true }, { false, true }, { true, true, 1, false, false, /* kept_ram */ true } };
                next.make_kept = [&](ggml_context * ctx) {
                    history.ctx = { ctx };
                    for (const auto & g : graphs) { g(); }
                    history.ctx.clear();
                };
            } else {
                next.choices = { { true, false }, { false, false } };
            }
            if (cpu) {
                next.choices = { { false, keeps, 1, true } };
            }
            for (bool there = enter(std::move(next)); there; there = enter_smaller()) {
                bool no_room = false;
                const bool ok = frames(no_room);
                if (!no_room) {
                    leave();
                    return ok;
                }
            }
        }
        return false;
    };

    // the network: the keyframes of each run, its first and its last frame
    const bool clip = n_frames > 1;
    // two GPUs: two runs at once, for they know nothing of each other. A run of one frame has it twice there
    const bool pairs = runs.size() > 1;
    auto runs_at = [&](size_t r) { // those that are computed together. Without a partner the last one is computed twice
        std::vector<size_t> res = { r };
        if (lanes) { res.push_back(std::min(r + 1, runs.size() - 1)); }
        return res;
    };
    auto add = [](inputs & all, const inputs & one, bool second) { for (const auto & [name, data] : one) { all.push_back({ name + (second ? "_1" : ""), data }); } };
    auto both = [&](const std::function<ggml_cgraph * ()> & build, const inputs & inp, std::vector<float> * res, bool & no_room, const char * as) {
        std::vector<std::pair<std::string, std::vector<float>>> more;
        if (lanes) {
            more.push_back({ "out_1", {} });
        }
        if (!compute(build, inp, res[0], no_room, as, &more)) { return false; }
        if (lanes) { res[1] = std::move(more[0].second); }
        return true;
    };
    auto network = [&](int i_frame, int n_runs = 1) {
        return [this, w, h, clip, i_frame, n_runs]() {
            auto g = std::make_unique<mtmd_graph_relay_vsr>(model, weights, &history, &windows, w / 2, h / 2, 0);
            set_lanes(*g);
            g->n_layers = n_layers;
            ggml_cgraph * gf = g->build_network(i_frame, clip, n_runs);
            graph = std::move(g);
            return gf;
        };
    };
    std::vector<std::array<std::vector<float>, 2>> latents(runs.size()); // of the keyframes of each run, [values, cells]
    std::vector<std::function<ggml_cgraph * ()>> graphs = { network(clip ? 1 : 0) };
    if (!run(NETWORK, ", network", graphs, clip, pairs ? network(1, 2) : std::function<ggml_cgraph * ()>(), [&](bool & no_room) {
        for (size_t r = 0; r < runs.size(); r += lanes ? 2 : 1) {
            const auto now = runs_at(r);
            std::vector<float> noise[2];
            for (size_t j = 0; j < now.size(); j++) { noise[j] = mtmd_gen_image_philox(seed, n_cells * (runs[now[j]].second > 1 ? 2 : 1) * n_values, (uint32_t) now[j]); }
            for (int k = 0; k < (lanes || runs[r].second > 1 ? 2 : 1); k++) {
                const auto times = mtmd_graph_relay_vsr::times_of(k);
                const upscale_inputs at(windows, w / 2, h / 2, mtmd_graph_relay_vsr::planes_of_network((int) times.size()), times);
                const float time = 1000.0f;
                std::vector<float> x[2], low_res[2], result[2];
                inputs inp;
                for (size_t j = 0; j < now.size(); j++) {
                    const auto [first, n] = runs[now[j]];
                    const int n_keys = n > 1 ? 2 : 1, key = std::min(k, n_keys - 1);
                    std::vector<float> cells(n_cells * n_values);
                    for (int v = 0; v < n_values; v++) {
                        std::copy_n(noise[j].begin() + ((size_t) v * n_keys + key) * n_cells, n_cells, cells.begin() + v * n_cells);
                    }
                    x[j]       = upscale_tokens(cells, w, h, n_values, false);
                    low_res[j] = upscale_squares(input_of(first + (key == 0 ? 0 : n - 1)), pw, ph, scale);
                    inputs one = { { "inp_latent", bytes_of(x[j]) }, { "inp_small", bytes_of(low_res[j]) }, { "inp_time", { &time, sizeof(time) } } };
                    at.add_to(one);
                    add(inp, one, j > 0);
                }
                if (!both(network(k, (int) now.size()), inp, result, no_room, "")) {
                    return false;
                }
                for (size_t j = 0; j < now.size(); j++) {
                    if (k == 1 && runs[now[j]].second == 1) { // its only frame stands for both
                        latents[now[j]][1] = latents[now[j]][0];
                        continue;
                    }
                    for (size_t i = 0; i < result[j].size(); i++) {
                        result[j][i] = x[j][i] - result[j][i];
                    }
                    const auto cells = upscale_tokens(result[j], w, h, n_values, true);
                    auto & latent = latents[now[j]][k];
                    latent.resize(cells.size());
                    for (size_t i = 0; i < cells.size(); i++) {
                        latent[i % n_cells * n_values + i / n_cells] = cells[i];
                    }
                }
            }
        }
        return true;
    })) {
        return false;
    }

    // the decoder: every frame of a run between its keyframes
    auto decoder = [&](int slot, int end, bool follows, int n_runs = 1) {
        return [this, w, h, side, slot, end, follows, n_runs]() {
            auto g = std::make_unique<mtmd_graph_relay_vsr>(model, weights, &history, &windows, w, h, side);
            set_lanes(*g);
            ggml_cgraph * gf = g->build_decoder(slot, 0, end, follows, n_runs);
            graph = std::move(g);
            return gf;
        };
    };
    graphs = { decoder(-1, clip ? 1 : 0, clip), decoder(0, 0, false) };
    if (clip) {
        graphs.push_back(decoder(1, 0, false));
    }
    const upscale_inputs earlier(windows, w, h, mtmd_graph_relay_vsr::planes_of_decoder(false, false), { 0, 0, 0 }), later(windows, w, h, mtmd_graph_relay_vsr::planes_of_decoder(false, true), { 0, 0, -1, 0 });
    double t_graphs = 0.0, t_pictures = 0.0;
    const double t_network = seconds() - t_begin;
    const bool ok = run(DECODER, ", decoder", graphs, true, pairs ? decoder(-1, 1, true, 2) : std::function<ggml_cgraph * ()>(), [&](bool & no_room) {
        std::future<void> picture[2]; // of the last frame of each run: put together while the card computes the next one
        for (size_t r = 0; r < runs.size(); r += lanes ? 2 : 1) {
            const auto now = runs_at(r);
            const int  n_both = (int) now.size(), n_most = std::max(runs[now[0]].second, runs[now.back()].second);
            const bool two_keys = lanes || runs[r].second > 1;
            std::vector<float> more[2];
            for (int slot = 0; slot < (two_keys ? 2 : 1); slot++) {
                const upscale_inputs at(windows, w, h, mtmd_graph_relay_vsr::planes_of_decoder(true, false), { 0 });
                inputs inp;
                for (int j = 0; j < n_both; j++) {
                    inputs one = { { "inp_latent", bytes_of(latents[now[j]][slot]) } };
                    at.add_to(one);
                    add(inp, one, j > 0);
                }
                if (!both(decoder(slot, 0, false, n_both), inp, more, no_room, "")) {
                    return false;
                }
            }
            for (int i = 0; i < n_most; i++) {
                const auto & at = i > 0 ? later : earlier;
                std::vector<float> pixels[2];
                inputs inp;
                for (int j = 0; j < n_both; j++) {
                    const auto [first, n] = runs[now[j]];
                    pixels[j] = input_of(first + std::min(i, n - 1)); // the shorter run goes on with its last frame, for nobody
                    inputs one = { { "inp_pixels", bytes_of(pixels[j]) } };
                    at.add_to(one);
                    add(inp, one, j > 0);
                }
                const double t = seconds();
                if (!both(decoder(-1, two_keys ? 1 : 0, i > 0, n_both), inp, more, no_room, i > 0 ? "a later frame" : "")) { // these are alike: one graph for them
                    return false;
                }
                t_graphs += seconds() - t;
                for (int j = 0; j < n_both; j++) {
                    const auto [first, n] = runs[now[j]];
                    if (i >= n || (i == 0 && first > 0) || (j > 0 && now[j] == now[0])) { continue; } // the run before makes its first frame
                    const double t = seconds();
                    if (picture[j].valid()) { picture[j].get(); }
                    picture[j] = std::async(std::launch::async, [pixels = std::move(pixels[j]), more = std::exchange(more[j], {}), width, height, scale, to = out + (first + i) * n_out]() {
                        upscale_output(pixels, more, width, height, scale, to);
                    });
                    t_pictures += seconds() - t;
                }
            }
        }
        const double t = seconds();
        for (auto & p : picture) { if (p.valid()) { p.get(); } }
        t_pictures += seconds() - t;
        return true;
    });
    windows = {};
    LOG_INF("%s: %d frames of %d x %d, %d times larger: network %.2f s, decoder %.2f s, of it its graphs %.2f s and waiting for the pictures %.2f s\n", __func__, n_frames, width, height, scale,
        t_network, seconds() - t_begin - t_network, t_graphs, t_pictures);
    return ok;
}

bool mtmd_gen_image_runner::upscale_how(int factor, float change) {
    if (!is_kandinsky_sr() && !is_seedvr2() && !is_supir()) {
        return factor == 0 || factor == upscale();
    }
    if (factor != 0 && factor != 2 && factor != 4) { // shortcut: it can draw a picture anew in its own size too, add 1 when that is asked for
        return false;
    }
    upscale_to     = factor == 0 ? 2 : factor;
    upscale_change = change < 0.0f ? 0.5f : std::min(change, 1.0f);
    return true;
}

bool mtmd_gen_image_runner::run_tiles(const std::string & shape, const tile_network & network, size_t n, const std::function<inputs(size_t i, int slot)> & give,
        const std::function<void(size_t i, const std::vector<float> & made)> & take, bool may_cpu, int part) {
    const auto one = network(1), two = network(2);
    for (bool cpu : { false, true }) {
        if (cpu && !may_cpu) { break; }
        running way;
        way.part       = part;
        way.shape      = shape;
        way.graphs     = { one };
        way.choices    = { { true, false }, { false, false } };
        way.pair       = !cpu && n > 1 ? two : std::function<ggml_cgraph * ()>();
        way.pair_rows  = 1;
        way.pair_apart = true;
        if (cpu) {
            way.choices = { { false, false, 1, true } };
        }
        for (bool there = enter(std::move(way)); there; there = enter_smaller()) {
            bool no_room = false, ok = true;
            const size_t n_at_once = lanes ? 2 : 1;
            for (size_t i = 0; ok && i < n; i += n_at_once) { // they are alike: one graph for them
                inputs inp;
                for (size_t j = 0; j < n_at_once; j++) { // without a partner the last one is computed twice
                    for (const auto & [name, data] : give(std::min(i + j, n - 1), (int) j)) { inp.push_back({ name + (j == 0 ? "" : "_1"), data }); }
                }
                std::vector<float> made;
                std::vector<std::pair<std::string, std::vector<float>>> second;
                if (lanes) { second.push_back({ "out_1", {} }); }
                ok = compute(lanes ? two : one, inp, made, no_room, lanes ? "two tiles" : "a tile", &second);
                if (ok) { take(i, made); }
                if (ok && lanes && i + 1 < n) { take(i + 1, second[0].second); }
            }
            if (!no_room) {
                leave();
                return ok;
            }
        }
    }
    leave();
    return false;
}

// red, then green, then blue, -1 to 1
static std::vector<float> planes_of(const uint8_t * rgba, int width, int height) {
    const size_t n = (size_t) width * height;
    std::vector<float> res(3 * n);
    for (size_t i = 0; i < res.size(); i++) { res[i] = rgba[i % n * 4 + i / n] / 127.5f - 1.0f; }
    return res;
}

bool mtmd_gen_image_runner::upscale_restored(const uint8_t * rgba, int width, int height, int n_frames, uint64_t seed, uint8_t * out) {
    static constexpr int unit = 16, n_channel = 16, n_mark = 2 * n_channel + 1; // pixels of a token along a side, values of a cell: noise, picture, mark
    const int scale = upscale(), W = width * scale, H = height * scale, pw = GGML_PAD(W, unit), ph = GGML_PAD(H, unit), w = pw / unit, h = ph / unit;
    const size_t n_plane = (size_t) pw * ph, n_pixel = (size_t) W * H;
    const int n_text = (int) model.cbx_tensors.at("v.gen.dit.positive_conditioning")->ne[1];
    auto seconds = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::vector<int32_t> text_pos(n_text);
    std::iota(text_pos.begin(), text_pos.end(), 0);
    std::vector<float> time(256);
    for (int i = 0; i < 128; i++) {
        const double angle = 1000.0 * std::pow(10000.0, -i / 128.0);
        time[i]       = (float) std::sin(angle);
        time[i + 128] = (float) std::cos(angle);
    }
    const int n_whole = GGML_PAD(n_frames - 1, 4) + 1; // the clip goes on with its last frame
    std::vector<int> sides;
    for (int side : { 21, 13, 5 }) { // frames that it draws at once: the more, the steadier
        side = std::min(side, n_whole);
        if (sides.empty() || side < sides.back()) { sides.push_back(side); }
    }
    for (int side : sides) {
        const double begun = seconds();
        const auto from  = upscale_tile_places(std::max(n_frames, side), side);
        const auto share = upscale_tile_shares(from, side, 1);
        const int t = 1 + (side - 1) / 4;
        const size_t n_cells = (size_t) w * h * t;
        auto cell_of = [&](size_t token, int i, int n) { // of the latent, for value i of a token whose cells have n values
            const size_t col = i / n % 2, row = i / n / 2, at = token % ((size_t) w * h);
            return ((token / ((size_t) w * h) * (2 * h) + at / w * 2 + row) * (2 * w) + at % w * 2 + col);
        };

        static constexpr size_t n_both = 2; // runs that go through the VAE at once: two GPUs take one each
        std::vector<std::vector<float>> latent(from.size()), shown(from.size());
        for (size_t r = 0; r < from.size(); r++) {
            auto & pixels = shown[r];
            pixels.resize(n_plane * 3 * side);
            for (int i = 0; i < side; i++) {
                const uint8_t * frame = rgba + (size_t) std::min(from[r] + i, n_frames - 1) * width * height * 4;
                const auto given = planes_of(frame, width, height);
                const auto large = upscale_plain(given, width, height, scale, /* cubic */ true);
                for (size_t k = 0; k < n_plane * 3; k++) { // behind the edges the last pixel goes on
                    const size_t x = std::min<size_t>(k % pw, W - 1), y = std::min<size_t>(k / pw % ph, H - 1);
                    pixels[(size_t) i * n_plane * 3 + k] = std::clamp(large[(k / n_plane * H + y) * W + x], -1.0f, 1.0f);
                }
            }
            if ((r + 1) % n_both != 0 && r + 1 < from.size()) { continue; }
            const size_t first = r / n_both * n_both;
            std::vector<const std::vector<float> *> given;
            std::vector<std::vector<float>> made;
            for (size_t i = first; i <= r; i++) { given.push_back(&shown[i]); }
            if (!run_vae(true, pw, ph, mtmd_gen_image_frame_groups(side), given, made)) { return false; }
            for (size_t i = first; i <= r; i++) { latent[i] = std::move(made[i - first]); shown[i] = {}; }
        }
        const double encoded = seconds();

        const restore_windows plans[2] = { restore_windows_of(w, h, t, n_text, false), restore_windows_of(w, h, t, n_text, true) };
        const tile_network network = [&](int n) {
            return [this, n_cells, &plans, n]() {
                auto g = std::make_unique<mtmd_graph_seedvr2>(weights);
                set_lanes(*g);
                g->n_layers = n_layers;
                ggml_cgraph * gf = g->build((int64_t) n_cells, plans, n);
                graph = std::move(g);
                return gf;
            };
        };
        std::vector<std::vector<float>> noise(from.size());
        std::vector<float> x[2];
        const bool drawn = run_tiles(std::to_string(pw) + " x " + std::to_string(ph) + ", " + std::to_string(side) + " frames", network, from.size(), [&](size_t r, int slot) {
            if (noise[r].empty()) { noise[r] = mtmd_gen_image_philox(seed, n_cells * 4 * n_channel, (uint32_t) r); }
            x[slot].resize(n_cells * 4 * n_mark);
            for (size_t k = 0; k < x[slot].size(); k++) {
                const int i = (int) (k % (4 * n_mark)), c = i % n_mark;
                const size_t cell = cell_of(k / (4 * n_mark), i, n_mark);
                x[slot][k] = c < n_channel ? noise[r][c * n_cells * 4 + cell] : c < 2 * n_channel ? latent[r][cell * n_channel + c - n_channel] : 1.0f;
            }
            inputs res = { { "inp_latent", bytes_of(x[slot]) }, { "inp_time", bytes_of(time) }, { "inp_text_pos", bytes_of(text_pos) } };
            for (int s = 0; s < 2; s++) {
                res.push_back({ "inp_order_" + std::to_string(s), bytes_of(plans[s].order) });
                res.push_back({ "inp_back_" + std::to_string(s), bytes_of(plans[s].back) });
                for (int a = 0; a < 3; a++) { res.push_back({ "inp_pos_" + std::to_string(s) + std::to_string(a), bytes_of(plans[s].pos[a]) }); }
            }
            return res;
        }, [&](size_t r, const std::vector<float> & v) { // one step from noise alone to the picture
            for (size_t k = 0; k < v.size(); k++) {
                const int i = (int) (k % (4 * n_channel)), c = i % n_channel;
                const size_t cell = cell_of(k / (4 * n_channel), i, n_channel);
                latent[r][cell * n_channel + c] = noise[r][c * n_cells * 4 + cell] - v[k];
            }
        }, side == sides.back());
        if (!drawn) { continue; }
        const double drew = seconds();

        std::vector<std::vector<float>> open(n_frames); // frames to which a run still adds
        const std::vector<float> whole(ph, 1.0f);
        for (size_t r = 0; r < from.size(); r++) {
            if (r % n_both == 0) {
                std::vector<const std::vector<float> *> given;
                std::vector<std::vector<float>> made;
                for (size_t i = r; i < std::min(r + n_both, from.size()); i++) { given.push_back(&latent[i]); }
                if (!run_vae(false, pw, ph, std::vector<int>(t, 1), given, made)) { return false; }
                for (size_t i = 0; i < made.size(); i++) { shown[r + i] = std::move(made[i]); }
            }
            const std::vector<float> pixels = std::exchange(shown[r], {});
            for (int i = 0; i < side && from[r] + i < n_frames; i++) {
                auto & large = open[from[r] + i];
                large.resize(n_pixel * 3, 0.0f);
                if (!upscale_tile_add(large, W, H, pixels.data() + (size_t) i * n_plane * 3, 0, 0, std::vector<float>(pw, share[r][i]), whole)) {
                    LOG_ERR("%s: the decoded picture holds a value that is not a number\n", __func__);
                    return false;
                }
            }
            for (int i = from[r]; i < (r + 1 < from.size() ? from[r + 1] : n_frames); i++) {
                auto like = upscale_plain(planes_of(rgba + (size_t) i * width * height * 4, width, height), width, height, scale, /* cubic */ true);
                for (float & v : like) { v = 0.5f * (v + 1.0f); }
                upscale_recolour(open[i], like, W, H);
                uint8_t * to = out + (size_t) i * n_pixel * 4;
                for (size_t k = 0; k < n_pixel; k++) {
                    for (int c = 0; c < 3; c++) { to[k * 4 + c] = (uint8_t) std::lround(std::clamp(open[i][c * n_pixel + k], 0.0f, 1.0f) * 255.0f); }
                    to[k * 4 + 3] = 255;
                }
                open[i] = {};
            }
        }
        LOG_INF("%s: %d frames of %d x %d, %d times larger in %zu runs of %d: encoder %.2f s, network %.2f s, decoder %.2f s\n", __func__, n_frames, width, height, scale, from.size(), side,
            encoded - begun, drew - encoded, seconds() - drew);
        return true;
    }
    return false;
}

bool mtmd_gen_image_runner::upscale_drawn(const uint8_t * rgba, int width, int height, int n_frames, uint64_t seed, uint8_t * out) {
    // all of its authors: the words, the steps and how they are guided
    static const std::string wanted = "Cinematic, High Contrast, highly detailed, taken using a Canon EOS R camera, hyper detailed photo - realistic maximum detail, 32k, Color Grading, ultra HD, extreme meticulous detailing, "
        "skin pore detailing, hyper sharpness, perfect without deformations.";
    static const std::string unwanted = "painting, oil painting, illustration, drawing, art, sketch, oil painting, cartoon, CG Style, 3D render, unreal engine, blurring, dirty, messy, worst quality, low quality, frames, watermark, "
        "signature, jpeg artifacts, deformed, lowres, over-smooth";
    static constexpr int   n_drawn = 50, least = 1024; // steps; pixels of the shorter side that it draws well
    static constexpr float most = 14.6146f, guided = 7.5f, guided_first = 4.0f, churn = 5.0f / n_drawn, churn_noise = 1.003f, held = 4.0f, held_until = 0.05f; // most: the strongest noise
    const int    scale = upscale(), W = width * scale, H = height * scale;
    const double more  = std::max(1.0, (double) least / std::min(W, H));
    const int    pw = std::max(64, (int) std::lround(W * more / 64) * 64), ph = std::max(64, (int) std::lround(H * more / 64) * 64), w = pw / n_downscale, h = ph / n_downscale;
    auto seconds = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::vector<float> texts[2];
    if (!encode_text(wanted, false, least, least, texts[0]) || !encode_text(unwanted, true, least, least, texts[1])) { return false; }
    GGML_ASSERT(texts[0].size() == texts[1].size());
    const int  n_rows = (int) (texts[0].size() / model.hparams.projection_dim);
    const auto layout = layout_of(std::vector<int32_t>(n_rows, 0), { { h, w } });
    struct forget { mtmd_gen_image_runner & r; ~forget() { r.seen.clear(); r.sees_noise = false; } } at_end { *this };

    for (int f = 0; f < n_frames; f++) {
        const double begun = seconds();
        const auto given = planes_of(rgba + (size_t) f * width * height * 4, width, height);
        auto pixels = upscale_to_size(given, width, height, pw, ph);
        for (float & v : pixels) { v = std::clamp(v, -1.0f, 1.0f); }
        std::vector<float> plain, centre; // the picture without its flaws, and its latent
        sees_noise = true;
        const bool cleaned = run_vae(true, pw, ph, { 1 }, pixels, seen);
        sees_noise = false;
        if (!cleaned || !run_vae(false, pw, ph, { 1 }, seen, plain) || !run_vae(true, pw, ph, { 1 }, plain, centre)) { return false; }
        const double encoded = seconds();

        std::vector<float> levels;
        for (int i = 0; i < n_drawn; i++) { levels.push_back(mtmd_gen_image_sd_sigma(999 * (n_drawn - i) / n_drawn)); }
        levels.push_back(0.0f);
        uint32_t n_draws = 0;
        auto noise = [&]() { return mtmd_gen_image_pack(mtmd_gen_image_philox(seed + f, seen.size(), n_draws++), n_channels); };
        std::vector<float> x = noise(), read(x.size()), clean(x.size());
        for (float & v : x) { v *= std::sqrt(1.0f + levels[0] * levels[0]); }
        n_steps = n_drawn;
        begin_steps({ &layout, &layout }, { n_rows, n_rows });
        std::vector<std::vector<float>> v;
        for (int i = 0; i < n_drawn; i++) {
            const float now = levels[i], raised = now * (1.0f + churn), next = levels[i + 1];
            const auto fresh = noise();
            for (size_t k = 0; k < x.size(); k++) { x[k] += fresh[k] * churn_noise * std::sqrt(raised * raised - now * now); }
            // the network knows its 1000 levels alone
            const float level = mtmd_gen_image_sd_sigma((int) std::lround(mtmd_gen_image_sd_level_of(raised / (1.0f + raised)).time)), s = level / (1.0f + level);
            for (size_t k = 0; k < x.size(); k++) { read[k] = x[k] / (1.0f + level); }
            if (!velocity(read, { texts[0].data(), texts[1].data() }, s, v)) { return false; }
            const float strength = guided + (guided_first - guided) * raised / most, back = next > held_until ? std::pow(now / most, held) : 0.0f;
            for (size_t k = 0; k < x.size(); k++) {
                clean[k] = read[k] - s * (v[1][k] + strength * (v[0][k] - v[1][k]));
                clean[k] -= back * (clean[k] - centre[k]);
                x[k] += (x[k] - clean[k]) / raised * (next - raised);
            }
            if (live && i + 1 < n_drawn && !show_picture(i + 1, n_drawn, clean, w, h, 1)) { x = clean; break; }
        }
        const double drew = seconds();
        std::vector<float> made;
        if (!run_vae(false, pw, ph, { 1 }, x, made)) { return false; }
        if (!std::all_of(made.begin(), made.end(), [](float v) { return std::isfinite(v); })) {
            LOG_ERR("%s: the decoded picture holds a value that is not a number\n", __func__);
            return false;
        }
        upscale_recolour(made, plain, pw, ph);
        made = upscale_to_size(made, pw, ph, W, H);
        uint8_t * to = out + (size_t) f * W * H * 4;
        const size_t n = (size_t) W * H;
        for (size_t i = 0; i < n; i++) {
            for (int c = 0; c < 3; c++) { to[i * 4 + c] = (uint8_t) std::lround((std::clamp(made[c * n + i], -1.0f, 1.0f) + 1.0f) * 127.5f); }
            to[i * 4 + 3] = 255;
        }
        LOG_INF("%s: %d x %d, %d times larger, drawn as %d x %d: encoder %.2f s, %d steps %.2f s, decoder %.2f s\n", __func__, width, height, scale, pw, ph, encoded - begun, n_drawn, drew - encoded, seconds() - drew);
    }
    return true;
}

bool mtmd_gen_image_runner::upscale_plainly(const uint8_t * rgba, int width, int height, int n_frames, uint8_t * out) {
    static constexpr int unit = mtmd_graph_hat::window;
    const int scale = upscale(), pw = GGML_PAD(width, unit), ph = GGML_PAD(height, unit);
    const size_t W = (size_t) width * scale, H = (size_t) height * scale;
    const auto begun = std::chrono::steady_clock::now();
    // its authors cut the picture into tiles of 512 pixels: smaller ones, for cards without room for them, change it a little
    for (int side = 512; side >= 64; side /= 2) {
        const int w = std::min(pw, side), h = std::min(ph, side);
        const auto xs = upscale_tile_places(pw, w), ys = upscale_tile_places(ph, h);
        const auto share_x = upscale_tile_shares(xs, w, scale), share_y = upscale_tile_shares(ys, h, scale);
        const size_t n_tiles = xs.size() * ys.size();
        const auto at = mtmd_graph_hat::places_of(w, h);
        const tile_network network = [&](int n) {
            return [this, w, h, n]() {
                auto g = std::make_unique<mtmd_graph_hat>(weights);
                set_lanes(*g);
                ggml_cgraph * gf = g->build(w, h, n);
                graph = std::move(g);
                return gf;
            };
        };
        std::vector<float> image[2];
        std::vector<std::vector<float>> made(n_tiles * n_frames);
        std::vector<float> large;
        size_t n_done = 0; // frames that are written
        bool sound = true;
        auto write = [&](size_t i_frame) {
            large.assign(W * H * 3, 0.0f);
            for (size_t i = 0; i < n_tiles; i++) {
                auto & tile = made[i_frame * n_tiles + i];
                for (float & v : tile) { v = 2.0f * v - 1.0f; }
                const size_t ix = i % xs.size(), iy = i / xs.size();
                sound = sound && upscale_tile_add(large, W, H, tile.data(), (size_t) xs[ix] * scale, (size_t) ys[iy] * scale, share_x[ix], share_y[iy]);
                tile = {};
            }
            uint8_t * to = out + i_frame * W * H * 4;
            for (size_t k = 0; k < W * H; k++) {
                for (int c = 0; c < 3; c++) { to[k * 4 + c] = (uint8_t) std::lround(std::clamp(large[c * W * H + k], 0.0f, 1.0f) * 255.0f); }
                to[k * 4 + 3] = 255;
            }
        };
        const bool ok = run_tiles("tiles of " + std::to_string(w) + " x " + std::to_string(h), network, n_tiles * n_frames, [&](size_t i, int slot) {
            const size_t t = i % n_tiles;
            image[slot] = upscale_tile_plain(rgba + i / n_tiles * width * height * 4, width, height, xs[t % xs.size()], ys[t / xs.size()], w, h);
            return inputs{ { "inp_image", bytes_of(image[slot]) }, { "inp_reads_0", bytes_of(at.reads[0]) }, { "inp_reads_1", bytes_of(at.reads[1]) }, { "inp_back_0", bytes_of(at.back[0]) },
                { "inp_back_1", bytes_of(at.back[1]) }, { "inp_reads_wide", bytes_of(at.reads_wide) }, { "inp_beside", bytes_of(at.beside) }, { "inp_beside_wide", bytes_of(at.beside_wide) },
                { "inp_mask", bytes_of(at.mask) } };
        }, [&](size_t i, const std::vector<float> & tile) {
            made[i] = tile;
            if (i == 0) { n_done = 0; }
            if (i + 1 == (n_done + 1) * n_tiles) { write(n_done++); }
        }, side == 64);
        if (!sound) {
            LOG_ERR("%s: the picture holds a value that is not a number\n", __func__);
            return false;
        }
        if (ok) {
            LOG_INF("%s: %d frames of %d x %d, %d times larger in %zu tiles of %d x %d: %.2f s\n", __func__, n_frames, width, height, scale, made.size(), w, h,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count());
            return true;
        }
        if (w < side && h < side) { side = GGML_PAD(std::max(w, h), 64); } // the next one has to be smaller than the picture
    }
    return false;
}

bool mtmd_gen_image_runner::upscale_tiles(const uint8_t * rgba, int width, int height, int n_frames, uint8_t * out) {
    static constexpr int tile = 1024, cells = tile / 8, w = cells / 2, n_values = 16, n_tokens = w * w; // the model knows this size alone
    static constexpr int n_together = 32; // tiles that go through a stage before the next one: their pixels take 384 MiB
    const int scale = upscale(), side = tile / scale, pw = std::max(width, side), ph = std::max(height, side);
    const auto xs = upscale_tile_places(pw, side), ys = upscale_tile_places(ph, side);
    const float level = upscale_level(scale, upscale_change);
    const auto & levels = model.hparams.gen_image_sigmas;
    const auto known = std::find_if(levels.begin(), levels.end(), [&](float t) { return std::fabs(t - level) < 1e-5f; });
    if (known == levels.end()) {
        LOG_ERR("%s: the file of the network has no noise level %g\n", __func__, level);
        return false;
    }
    const int i_time = (int) (known - levels.begin());
    const tile_network network = [&](int n_tiles) {
        return [this, i_time, n_tiles]() {
            auto g = std::make_unique<mtmd_graph_kandinsky_sr>(model, weights);
            set_lanes(*g);
            g->n_layers = n_layers;
            ggml_cgraph * gf = g->build_velocity(w, w, i_time, n_tiles);
            graph = std::move(g);
            return gf;
        };
    };
    std::vector<int32_t> pos[2];
    for (int i = 0; i < n_tokens; i++) {
        pos[0].push_back(i / w);
        pos[1].push_back(i % w);
    }
    // where a value of a token lies in the latent: [16, cells]. What the network reads has the channels together, what it gives has them apart
    auto place = [&](int token, int i, bool given) {
        const int row = given ? i / 2 % 2 : i / (2 * n_values), col = given ? i % 2 : i / n_values % 2, c = given ? i / 4 : i % n_values;
        return ((size_t) (token / w * 2 + row) * cells + token % w * 2 + col) * n_values + c;
    };
    auto stage_of_vae = [&](bool encode, const std::vector<float> & inp, std::vector<float> & res) {
        const size_t n = inp.size() / (encode ? (size_t) tile * tile * 3 : (size_t) cells * cells * n_values);
        bool no_room = false;
        const bool ok = run_groups(encode, tile, tile, std::vector<int>(n, 1), inp, res, /* cpu */ false, no_room);
        if (!no_room) {
            return ok;
        }
        res.clear();
        for (size_t i = 0; i < n; i++) { // in parts of a tile, or on the CPU
            std::vector<float> part;
            if (!run_vae(encode, tile, tile, { 1 }, std::vector<float>(inp.begin() + i * (inp.size() / n), inp.begin() + (i + 1) * (inp.size() / n)), part)) {
                return false;
            }
            res.insert(res.end(), part.begin(), part.end());
        }
        return true;
    };
    auto seconds = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double took[3] = {};
    const size_t n_tiles = xs.size() * ys.size(), n_all = n_tiles * n_frames, W = (size_t) width * scale, H = (size_t) height * scale, n_pixels = (size_t) tile * tile * 3;
    const auto share_x = upscale_tile_shares(xs, side, scale), share_y = upscale_tile_shares(ys, side, scale);
    std::vector<float> large;
    for (size_t from = 0; from < n_all; from += n_together) {
        const size_t n = std::min<size_t>(n_together, n_all - from);
        double t = seconds();
        auto next = [&](int stage) { const double now = seconds(); took[stage] += now - t; t = now; };
        std::vector<float> pixels, latent, result;
        for (size_t i = from; i < from + n; i++) {
            const uint8_t * frame = rgba + i / n_tiles * width * height * 4;
            const auto part = upscale_tile_of(frame, width, height, xs[i % n_tiles % xs.size()], ys[i % n_tiles / xs.size()], side, scale);
            pixels.insert(pixels.end(), part.begin(), part.end());
        }
        if (!stage_of_vae(true, pixels, latent)) {
            return false;
        }
        pixels.clear();
        next(0);
        std::vector<float> after = latent, x[2];
        if (!run_tiles("tiles of " + std::to_string(tile) + " x " + std::to_string(tile), network, n, [&](size_t i, int slot) {
            const size_t at = i * cells * cells * n_values;
            x[slot].resize((size_t) n_tokens * 4 * n_values);
            for (size_t k = 0; k < x[slot].size(); k++) { x[slot][k] = latent[at + place((int) (k / 64), (int) (k % 64), false)]; }
            return inputs{ { "inp_latent", bytes_of(x[slot]) }, { "inp_pos_0", bytes_of(pos[0]) }, { "inp_pos_1", bytes_of(pos[1]) } };
        }, [&](size_t i, const std::vector<float> & v) {
            for (size_t k = 0; k < v.size(); k++) {
                const size_t at = i * cells * cells * n_values + place((int) (k / 64), (int) (k % 64), true);
                after[at] = latent[at] - level * v[k];
            }
        }, true)) {
            return false;
        }
        latent = std::move(after);
        next(1);
        if (!stage_of_vae(false, latent, pixels)) {
            return false;
        }
        for (size_t i = from; i < from + n; i++) {
            const size_t ix = i % n_tiles % xs.size(), iy = i % n_tiles / xs.size();
            if (i % n_tiles == 0) { large.assign(W * H * 3, 0.0f); }
            if (!upscale_tile_add(large, W, H, pixels.data() + (i - from) * n_pixels, xs[ix] * scale, ys[iy] * scale, share_x[ix], share_y[iy])) {
                LOG_ERR("%s: the decoded picture holds a value that is not a number\n", __func__);
                return false;
            }
            if ((i + 1) % n_tiles == 0) {
                uint8_t * to = out + i / n_tiles * W * H * 4;
                for (size_t k = 0; k < W * H; k++) {
                    for (int c = 0; c < 3; c++) { to[k * 4 + c] = (uint8_t) std::lround(std::clamp(large[c * W * H + k], 0.0f, 1.0f) * 255.0f); }
                    to[k * 4 + 3] = 255;
                }
            }
        }
        next(2);
    }
    LOG_INF("%s: %d frames of %d x %d, %d times larger in %zu tiles: encoder %.2f s, network %.2f s, decoder %.2f s\n", __func__, n_frames, width, height, scale, n_all, took[0], took[1], took[2]);
    return true;
}

bool mtmd_gen_image_runner::encode(const uint8_t * rgba, int width, int height, int n_frames, std::vector<float> & latent, int n_grey, bool ends) {
    const int    p = n_vae_patch, w = width / p, h = height / p;
    const size_t n_plane = (size_t) w * h, n_frame = n_plane * n_colors * p * p;
    std::vector<float> pixels(n_frame * n_frames, 0.0f);
    for (size_t i = 0; i < (size_t) width * height * (n_frames - n_grey); i++) {
        const int    x = (int) (i % width), y = (int) (i / width % height);
        const int    given = (int) (i / ((size_t) width * height)), frame = ends && given == n_frames - n_grey - 1 ? n_frames - 1 : given;
        const size_t cell = frame * n_frame + (size_t) (y / p) * w + x / p;
        for (int c = 0; c < n_colors; c++) {
            pixels[cell + ((c * p + x % p) * p + y % p) * n_plane] = rgba[i * 4 + c] / 127.5f - 1.0f;
        }
    }
    if (n_time != 4 && n_frames > 1) {
        LOG_ERR("%s: this model takes a picture as input, not a clip\n", __func__);
        return false;
    }
    return run_vae(true, width, height, mtmd_gen_image_frame_groups(n_frames), pixels, latent);
}

bool mtmd_gen_image_runner::decode_h3(const std::vector<float> & latent, int width, int height, int n_frames, std::vector<float> & pixels) {
    static constexpr int tile = 16, n_step = 5, n_used = 17, n_over = 5;
    const int n_latent = is_h3_image() ? 1 : 7, n_skip = is_h3_image() ? 0 : 3; // latent frames of a run and to the next run; frames that it gives, that go over, that are left out before both
    const int w = width / n_downscale, h = height / n_downscale, lt = latent_frames(n_frames), n_runs = std::max(1, (lt - 2) / n_step);
    const int tw = std::min(w, tile), th = std::min(h, tile), pw = tw * n_downscale, ph = th * n_downscale;
    struct part_t { int run, x, y, before[2], after[2]; }; // cells, and pixels that a neighbour has too
    std::vector<part_t> parts;
    std::vector<float>  inp;
    const auto xs = mtmd_gen_image_h3_tiles(w, tile), ys = mtmd_gen_image_h3_tiles(h, tile);
    auto shared = [&](const std::vector<int> & at, size_t i) { return i > 0 && i < at.size() ? (at[i - 1] + tile - at[i]) * n_downscale : 0; };
    for (int run = 0; run < n_runs; run++) {
        for (size_t iy = 0; iy < ys.size(); iy++) {
            for (size_t ix = 0; ix < xs.size(); ix++) {
                parts.push_back({ run, xs[ix], ys[iy], { shared(xs, ix), shared(ys, iy) }, { shared(xs, ix + 1), shared(ys, iy + 1) } });
                for (int t = 0; t < n_latent; t++) {
                    const size_t frame = (size_t) std::min(run * n_step + t, lt - 1) * w * h; // behind the end the last one again
                    for (int y = 0; y < th; y++) {
                        const auto row = latent.begin() + (frame + (size_t) (ys[iy] + y) * w + xs[ix]) * n_channels;
                        inp.insert(inp.end(), row, row + tw * n_channels);
                    }
                }
            }
        }
    }
    const size_t n_plane = (size_t) width * height;
    auto each = [&](size_t i, const std::vector<float> & part) {
        const part_t & p = parts[i];
        if (i == 0) {
            pixels.assign(n_plane * n_colors * n_frames, 0.0f);
        }
        for (int t = 0; t < n_used + n_over && p.run * n_used + t < n_frames; t++) {
            // the frames that go over: this run fades in over those of the one before, whose last ones fade out
            const float now = t < n_over && p.run > 0 ? (float) t / n_over : t >= n_used && p.run + 1 < n_runs ? 1.0f - (float) (t - n_used) / n_over : 1.0f;
            const int   from = t + n_skip + (t >= n_used ? n_skip : 0);
            for (int c = 0; c < n_colors; c++) {
                for (int y = 0; y < ph; y++) {
                    const float   s   = now * mtmd_gen_image_h3_share(y, ph, p.before[1], p.after[1]);
                    const float * src = part.data() + ((size_t) (from * n_colors + c) * ph + y) * pw;
                    float *       dst = pixels.data() + ((size_t) (p.run * n_used + t) * n_colors + c) * n_plane + (size_t) (p.y * n_downscale + y) * width + p.x * n_downscale;
                    for (int x = 0; x < pw; x++) {
                        dst[x] += s * mtmd_gen_image_h3_share(x, pw, p.before[0], p.after[0]) * src[x];
                    }
                }
            }
        }
    };
    const std::vector<int> groups(parts.size(), n_latent);
    std::vector<float> none;
    bool no_room = false;
    const bool ok = run_groups(false, pw, ph, groups, inp, none, /* cpu */ false, no_room, each);
    return no_room ? run_groups(false, pw, ph, groups, inp, none, /* cpu */ true, no_room, each) : ok;
}

std::string mtmd_gen_image_runner::look_name() const {
    std::string name = PROJECTOR_TYPE_NAMES.at(model.proj_type) + "-" + std::to_string(n_channels);
    if (is_sd()) { name += "-" + std::to_string(model.hparams.projection_dim); } // its versions have different decoders
    if (is_h3_image()) { name += "-image"; } // its decoder is not that of the clips
    return name;
}

const latent_look * mtmd_gen_image_runner::look_of(const std::string & name) const {
    if (const auto it = latent_looks_known().find(name); it != latent_looks_known().end()) { return &it->second; }
    const auto it = looks.find(name);
    return it == looks.end() ? nullptr : &it->second;
}

void mtmd_gen_image_runner::learn(const std::string & name, const std::vector<float> & cells, int n_values, const std::vector<float> & made, int n_out) {
    const char * o = llama_moe_get_opt("live-looks"); // 1: tells the weights, for the list of the known ones
    const bool tell = o && std::atoi(o) != 0;
    if (!tell && look_of(name)) { return; }
    const auto look = latent_look_of(cells, n_values, made, n_out);
    if (look.empty()) { return; }
    LOG_INF("%s: %s: %.1f %% of what is seen is known before it is decoded\n", __func__, name.c_str(), 100.0 * latent_look_fits(look, cells, made));
    if (tell) { LOG_INF("LOOK %s\n", latent_look_line(name, look).c_str()); }
    looks[name] = look;
}

bool mtmd_gen_image_runner::show_picture(int step, int n_steps, const std::vector<float> & cells, int w, int h, int n_frames) {
    static constexpr int most = 16; // frames of a clip: enough to see it move
    const latent_look * look = look_of(look_name());
    if (!look || look->n_values != n_channels || look->n_out != 3) { return live(step, n_steps, w, h, 0, nullptr); }
    const int n = std::min(n_frames, most);
    std::vector<uint8_t> out((size_t) n * w * h * 3);
    for (int f = 0; f < n; f++) {
        const size_t from = (size_t) (n > 1 ? f * (n_frames - 1) / (n - 1) : 0) * w * h;
        for (size_t i = 0; i < (size_t) w * h; i++) {
            float rgb[3];
            look->apply(&cells[(from + i) * n_channels], rgb);
            for (int c = 0; c < 3; c++) { out[((size_t) f * w * h + i) * 3 + c] = (uint8_t) std::lround(255.0f * std::clamp(rgb[c], 0.0f, 1.0f)); }
        }
    }
    return live(step, n_steps, w, h, n, out.data());
}

void mtmd_gen_image_runner::learn_picture(const std::vector<float> & cells, int w, int h, int n_frames, const uint8_t * rgba, int width, int height, int n_made) {
    std::vector<float> made((size_t) n_frames * w * h * 3, 0.0f);
    const int bx = width / w, by = height / h;
    for (int f = 0; f < n_frames; f++) {
        const uint8_t * frame = rgba + (size_t) (n_frames > 1 ? (int64_t) f * (n_made - 1) / (n_frames - 1) : 0) * width * height * 4;
        for (int y = 0; y < h * by; y++) {
            for (int x = 0; x < w * bx; x++) {
                float * to = &made[((size_t) f * w * h + (size_t) (y / by) * w + x / bx) * 3];
                for (int c = 0; c < 3; c++) { to[c] += frame[((size_t) y * width + x) * 4 + c] / (255.0f * bx * by); }
            }
        }
    }
    learn(look_name(), cells, n_channels, made, 3);
}

bool mtmd_gen_image_runner::decode(const std::vector<float> & latent, int width, int height, int n_frames, uint8_t * rgba) {
    std::vector<float> pixels;
    if (is_music()) {
        std::vector<float> sound;
        return decode_sound(latent, sound);
    }
    if (is_h3() ? !decode_h3(latent, width, height, n_frames, pixels) : !run_vae(false, width, height, mtmd_gen_image_latent_groups(latent_frames(n_frames), n_group, n_group_ahead), latent, pixels)) {
        return false;
    }
    if (!mtmd_gen_image_to_rgba(pixels, width, height, n_frames, n_vae_patch, n_colors, rgba, /* solid */ !is_ming())) {
        LOG_ERR("%s: the decoded picture holds a value that is not a number\n", __func__);
        return false;
    }
    return true;
}

//
// memory of the stages
//

// the fastest first: less work memory costs little, copies of the weights more, a prefix that is computed in each step the most of the ways on the card
std::vector<mtmd_gen_image_runner::choice> mtmd_gen_image_runner::network_choices(bool with_kept, bool with_together) {
    std::vector<choice> res;
    for (bool kept : { true, false }) {
        for (bool weights : { true, false }) {
            for (int n : { 1, 4, 16 }) {
                if (!kept || with_kept) {
                    if (weights && with_together) {
                        res.push_back({ weights, kept, n, false, /* together */ true });
                    }
                    res.push_back({ weights, kept, n });
                }
            }
        }
    }
    res.push_back({ false, false, 1, /* cpu */ true });
    return res;
}

bool mtmd_gen_image_runner::enter(running next) {
    compare_claim();
    leave();
    if (model.reading.valid()) {
        model.reading.get(); // the weights are in RAM
    }
    stage = std::move(next);
    return enter_choice();
}

void mtmd_gen_image_runner::compare_claim() {
    const size_t warm = all_steps ? 0 : 1; // the first step of a request loads kernels and records
    if (claim > 0.0 && took.size() > warm && middles.empty()) { // the promise is for a whole step
        std::sort(took.begin() + warm, took.end());
        const double t = took[warm + (took.size() - 1 - warm) / 2];
        LOG_INF("%s: DECISION media_split: %.0f ms a step were promised, %.0f ms measured (%+.0f %%), %.0f ms on one GPU\n", __func__, 1e3 * claim, 1e3 * t, 100.0 * (t / claim - 1.0), 1e3 * alone);
        if (!llama_moe_get_opt("media-split") && !settled && alone > 0.0 && t >= alone) { // placed at the start: decided there
            llama_gpu_planner_fork().ran(claim_job, claim_way, claim_size, t);
            missed = true;
        } else if (is_magi() && !llama_moe_get_opt("media-split")) { // the next clip compares it with the promise of the other way
            llama_gpu_planner_fork().ran(claim_job, claim_way, claim_size, t);
        }
    }
    claim = 0.0;
    took.clear();
    int n = 0, n_taken = 0;
    for (const auto & [key, m] : middles) {
        n       += m->gauge.n_steps;
        n_taken += m->gauge.n_taken;
    }
    if (n > 0) {
        LOG_INF("%s: DECISION stepreuse: %d of %d passes took the middle layers of an earlier step\n", __func__, n_taken, n);
    }
}

bool mtmd_gen_image_runner::enter_smaller() {
    claim = 0.0; // it was for another way
    smaller = true;
    if (split || lanes) {
        LOG_WRN("%s: SLOW: the cards have no room for %s, one card goes on alone\n", __func__, by_cells() ? "their parts of the frames" : lanes ? "their token rows" : "the parts of the matrices");
    }
    if (lanes) {
        stage.i_choice = 0; // one card, all its ways
        stage.least    = 1;
    } else if (!stage.alone && stages.has_others(mtmd_gen_image_parts()[stage.part].name)) {
        stage.alone = true;
    } else if (card.layered() && !stage.tokens.empty()) {
        stage.least = n_chunks + 1; // the same way with smaller pieces, the next one when none is small enough
    } else {
        stage.i_choice++;
    }
    return enter_choice();
}

void mtmd_gen_image_runner::leave() {
    unplace();
    if (units && units->load.valid()) { units->load.wait(); } // it reads `units`
    units.reset(); // a layer may be on its way to a place that goes now
    units_here.clear();
    if (lanes) {
        lanes->done();
    }
    drop_middles(); // the graphs lay behind them
    kept_parts.reset();
    no_middles = false;
    split.reset();
    if (lanes && from_home) {
        lanes->done();
        home      = std::move(lanes);
        from_home = false;
        card.share(home->front()); // for the stages that run on the first card alone
    }
    lanes.reset();
    if (!home) {
        cards.reset(); // a chat model may have come to one of them
    }
    stages.leave();
    graph.reset();
    prefixes.clear();
    history = {};
    weights.clear();
    buf_ram.reset();
    ctx_ram.reset();
    card.parts.erase("kept");
    buf_kept.reset();
}

void mtmd_gen_image_runner::end() {
    compare_claim();
    leave();
    stages.end();
    card.on_cpu = false;
    if (!stays) {
        drop_home();
        card.lift(); // its weights stay where they are until somebody needs their blocks
        settled = false;
    }
}

int mtmd_gen_image_runner::layers_of(size_t & bytes) const {
    std::map<std::string, std::set<int>> rows;
    bytes = 0;
    for (const auto & [name, t] : model.cbx_tensors) {
        bytes += ggml_nbytes(t);
        for (size_t at = name.find('.'); at != std::string::npos; at = name.find('.', at + 1)) {
            const std::string before = name.substr(0, at + 1);
            if (const int il = llama_layer_of_name_fork(name, before); il >= 0) { rows[before].insert(il); break; }
        }
    }
    size_t n = 0;
    for (const auto & [before, row] : rows) { n = std::max(n, row.size()); }
    return (int) n;
}

void mtmd_gen_image_runner::rest() {
    leave();
    drop_home();
    split.reset();
    cards.reset();
    card.close();
    settled = false;
}

void mtmd_gen_image_runner::drop_home() {
    if (home) {
        card.share(0);
        home.reset();
    }
}

std::vector<std::string> mtmd_gen_image_runner::all_prefixes() {
    std::vector<std::string> res;
    for (const auto & part : mtmd_gen_image_parts()) {
        res.insert(res.end(), part.prefixes.begin(), part.prefixes.end());
    }
    return res;
}

double mtmd_gen_image_runner::bytes_to_place() const {
    double res = 0.0;
    for (const auto & [name, t] : model.cbx_tensors) {
        res += card.ahead.count(t) ? 0 : ggml_nbytes(t);
    }
    return res;
}

void mtmd_gen_image_runner::pick_layers(double seconds, int n) {
    const char * o = llama_moe_get_opt("media-layers");
    const std::string way = o ? o : "auto";
    card.ahead.clear();
    graph_seconds = seconds;
    link_load     = 0.0;
    if (way == "all" || !mtmd_split_cards::ahead()) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backends.backend);
    const double link = std::max(1.0, llama_link_gbs_fork(dev) * 1e9);
    for (int part : { NETWORK_HIGH, NETWORK }) {
        const std::string & prefix = mtmd_gen_image_parts()[part].prefixes[0];
        // the layers are the longest row of numbers behind one name: "text_embedding.0" is none
        std::map<std::string, std::map<int, double>> rows;
        for (const auto & [name, t] : model.cbx_tensors) {
            for (size_t at = name.rfind(prefix, 0) == 0 ? name.find('.', prefix.size() - 1) : std::string::npos; at != std::string::npos; at = name.find('.', at + 1)) {
                const std::string before = name.substr(0, at + 1);
                if (const int il = llama_layer_of_name_fork(name, before); il >= 0) {
                    rows[before][il] += ggml_nbytes(t);
                    break;
                }
            }
        }
        const auto longest = std::max_element(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.second.size() < b.second.size(); });
        if (longest == rows.end()) {
            continue;
        }
        const auto & layers = longest->second;
        auto layer_of = [&](const std::string & name) { return llama_layer_of_name_fork(name, longest->first); };
        layer_need need;
        for (const auto & [name, t] : model.cbx_tensors) {
            need.outside += name.rfind(prefix, 0) == 0 && layer_of(name) < 0 ? ggml_nbytes(t) : 0;
        }
        need.layers = (int) layers.size();
        for (const auto & [il, b] : layers) {
            need.layer = std::max(need.layer, b);
        }
        const int stay = n >= 0 ? std::min(n, need.layers) : way == "auto" ? need.stay(seconds, link) : std::max(0, std::min(need.layers, atoi(way.c_str())));
        n_stay = stay;
        n_of   = need.layers;
        link_load = seconds > 0.0 ? need.layer * need.layers / link / seconds : 0.0;
        if (stay < need.layers) {
            for (const auto & [name, t] : model.cbx_tensors) {
                const int il = name.rfind(prefix, 0) == 0 ? layer_of(name) : -1;
                // evenly spread, so that the sending catches up; weights of few rows stay: their operation would go to the CPU
                const bool stays_here = il >= 0 && stay > 0 && (il == 0 || il * stay / need.layers != (il - 1) * stay / need.layers);
                if (il >= 0 && !stays_here && ggml_n_dims(t) == 2 && t->ne[1] >= 32) {
                    card.ahead.insert(t);
                }
            }
        }
        LOG_INF("%s: DECISION media_layers: %s: %d of %d layers of %.0f MiB stay, %.0f MiB of other weights; the next layer comes in %.1f ms, one computes for %.1f ms%s\n", __func__,
                mtmd_gen_image_parts()[part].name, stay, need.layers, need.layer / 1048576.0, need.outside / 1048576.0, 1e3 * need.layer / link, 1e3 * seconds / need.layers,
                n >= 0 ? " (tried)" : way == "auto" ? "" : " (set by hand)");
    }
}

// The rule knows whole layers. Near its limit matrices of different size make the GPU wait, so a layer more has to show that it makes the step faster (1 %, more than two equal steps differ)
double mtmd_gen_image_runner::fewest_layers(const std::function<double()> & run) {
    const double seconds = graph_seconds;
    const double room    = llama_layer_pool_room_fork(ggml_backend_get_device(backends.backend));
    auto time = [&](int n) {
        leave();
        drop_home();
        card.lift();
        claim = 0.0;
        took.clear();
        pick_layers(seconds, n);
        const double t = bytes_to_place() < room ? run() : INFINITY;
        LOG_INF("%s: DECISION media_layers: %d of %d layers stay: %.1f ms a step\n", __func__, n, n_of, 1e3 * t);
        return t;
    };
    const int least = n_stay, all = n_of;
    std::map<int, double> t = { { least, time(least) } };
    t[all] = time(all);
    int few = least, enough = all;
    if (std::isinf(t[all]) || t[least] <= 1.01 * t[all]) {
        enough = least;
    }
    while (enough - few > 1 && enough != least) {
        const int n = (few + enough) / 2;
        t[n] = time(n);
        (t[n] <= 1.01 * t[all] ? enough : few) = n;
    }
    return time(enough);
}

bool mtmd_gen_image_runner::settle(const std::function<bool()> & warm) {
    const int64_t t0 = ggml_time_us();
    if (model.reading.valid()) {
        model.reading.get(); // the weights are in RAM
    }
    stays = settled = turns = smaller = false;
    end();
    const double bytes = bytes_to_place();
    if (bytes_in_ram(NETWORK) == 0.0 || !card.layered() || bytes > (double) llama_layer_pool_room_fork(ggml_backend_get_device(backends.backend))) {
        return false;
    }
    stays = true;
    all_steps = true;
    bool ok = true;
    auto run = [&]() {
        ok = ok && warm();
        return ok ? last_step : INFINITY;
    };
    searching = !card.ahead.empty() && !llama_moe_get_opt("media-layers") && link_load > 0.5; // else the link has half of its time left: a layer more could win nothing
    if (searching) {
        fewest_layers(run);
        searching = false;
    } else {
        run();
    }
    missed = false;
    compare_claim();
    std::set<std::string> tried;
    while (ok && missed) { // the next plan knows what this way took
        one_wins = !tried.insert(claim_way).second;
        LOG_WRN("%s: DECISION media_split: %s took longer than one GPU, the next best way is tried\n", __func__, claim_way.c_str());
        missed = false;
        leave();
        drop_home();
        run();
        compare_claim();
    }
    all_steps = false;
    leave();
    settled = ok && (home ? home->stands() : card.stands(model, all_prefixes(), {}));
    turns   = ok && !settled && !smaller && !card.on_cpu;
    LOG_INF("%s: DECISION media_places: %s (%.2f s)\n", __func__, settled ? "the weights of all stages stay on the cards, no request moves them" :
            turns ? "the stages take turns beside the text encoder, their weights come from RAM" :
            "the stages have no room beside the text encoder, its weights wait in RAM meanwhile", (ggml_time_us() - t0) / 1e6);
    stays = settled;
    end();
    return settled;
}

// the weights of the network with the ones of its first layer in every layer: they find room on a small card, and the graph computes as long as with all of them
static std::map<std::string, ggml_tensor *> one_layer_of(const std::map<std::string, ggml_tensor *> & weights, const std::string & prefix) {
    auto res = weights;
    for (auto & [name, t] : res) {
        for (size_t at = name.rfind(prefix, 0) == 0 ? name.find('.', prefix.size()) : std::string::npos; at != std::string::npos; at = name.find('.', at + 1)) {
            const size_t end = name.find_first_not_of("0123456789", at + 1);
            if (end != std::string::npos && end > at + 1 && name[end] == '.') {
                const auto first = weights.find(name.substr(0, at + 1) + "0" + name.substr(end));
                if (first != weights.end() && ggml_are_same_shape(first->second, t)) {
                    t = first->second;
                }
                break;
            }
        }
    }
    return res;
}

// Each GPU computes a whole pass of its own, all of them at the same time, as in a step. The weights may still be on their way from the drive: what they hold does not change the time
std::vector<double> mtmd_gen_image_runner::time_network(const std::vector<size_t> & gpus) {
    const std::string & prefix = mtmd_gen_image_parts()[stage.part].prefixes[0];
    const int n = (int) gpus.size(), rows = stage.tokens[0].first;
    auto one_by_one = [&]() {
        std::vector<double> each;
        for (size_t j : gpus) {
            each.push_back(time_network({ j })[0]);
        }
        return each;
    };
    if (n > 1 && stage.one_pass) { return one_by_one(); }
    std::vector<ggml_backend_t> on;
    for (size_t j : gpus) {
        on.push_back(cards->all[j]);
    }
    lanes = std::make_unique<mtmd_lane_cards>(on, backends.backend_cpu);
    lanes->apart = true;
    lanes->set_weights(one_layer_of(weights, prefix), { prefix });
    for (int j = 1; j <= n; j++) {
        lanes->borders.push_back(j * rows);
    }
    const auto build = [this, n]() { return stage.copies(n); };
    std::vector<double> res;
    for (bool whole : { true, false }) { // else some weights are sent to it: a small card is a little faster than that
        n_layers = std::min(2, model.hparams.n_layer);
        std::vector<double> room;
        for (int j = 0; j < n; j++) {
            room.push_back(lanes->has(j) - (whole ? lanes->whole() : 0.0));
        }
        if (fit_pieces(rows, 1, room, [&](bool places) { return lanes->needs(build, places); }) && lanes->lay(build)) {
            res = mtmd_time_by_length(model.hparams.n_layer, [&](int n) -> std::vector<double> {
                n_layers = n;
                ggml_cgraph * gf = lanes->alloc(build, std::to_string(n) + " layers");
                return gf ? lanes->time(gf) : std::vector<double>();
            });
            break;
        }
    }
    n_layers = 0;
    n_chunks = 1;
    lanes.reset();
    if (n > 1 && (res.empty() || *std::min_element(res.begin(), res.end()) <= 0.0)) { // one of them cannot, or they have no stamps: one after the other
        return one_by_one();
    }
    if (res.empty()) {
        LOG_WRN("%s: %s cannot run a step\n", __func__, ggml_backend_name(on[0]));
        return { 0.0 };
    }
    for (double & s : res) {
        s *= (double) rows_of_a_step().second / rows; // shortcut: the other passes by their rows, in a line; time each when their lengths differ a lot
    }
    return res;
}

int mtmd_gen_image_runner::rows_of(const choice & c) const {
    int res = 0;
    for (const auto & [all, before] : stage.tokens) {
        res = std::max(res, all);
    }
    return c.together ? rows_of_a_step().second : res;
}

void mtmd_gen_image_runner::count_ops(ggml_cgraph * gf) {
    if (n_chunks == 1) {
        n_ops = (double) ggml_graph_n_nodes(gf) / (n_layers > 0 ? n_layers : model.hparams.n_layer);
    }
}

bool mtmd_gen_image_runner::fit_pieces(int rows, int least, const std::vector<double> & room, const std::function<std::vector<double>(bool places)> & measure) {
    const double ops = n_layers > 0 ? n_layers : model.hparams.n_layer;
    for (bool places : { true, false }) {
        // a matmul of fewer than 32 rows of tokens goes to the CPU, and the schedulers have places for so many operations
        const int n = ppx_passes(rows, room, least, std::max(1, rows / 32), [&](int k) {
            n_chunks = k;
            if (k > 1 && k * n_ops * ops > MTMD_SCHED_OPS * (double) (lanes ? lanes->n_cards() : 1)) {
                return std::vector<double>(room.size(), 1e18);
            }
            return measure(places);
        });
        if (n > 0) {
            n_chunks = n;
            return true;
        }
    }
    n_chunks = 1;
    return false;
}

// its passes one after the other, or each matrix once for all of them
gpu_share mtmd_gen_image_runner::network_on_one(double seconds, double bytes, const gpu_now & gpu) {
    double kept = 0.0, all = 0.0, again = 0.0;
    for (const auto & [n, before] : stage.tokens) {
        kept  += 2.0 * model.hparams.n_layer * model.hparams.n_embd * before * ggml_type_size(GGML_TYPE_F16);
        all   += n;
        again += n - before;
    }
    gpu_share best;
    best.work = gpu.room + 1.0; // no way
    double t_best = INFINITY;
    for (const auto & c : stage.choices) {
        if (c.kept || !c.weights || c.cpu || c.n_chunks > 1) {
            continue; // fit_pieces finds their number
        }
        const auto & graphs = stage.graphs_of(c);
        if (!fit_pieces(rows_of(c), 1, { gpu.room }, [&](bool places) { return std::vector<double>{ (double) card.measure(graphs, places) }; })) {
            continue;
        }
        gpu_share s;
        s.weights = bytes;
        s.in_ram  = card.waiting(model, mtmd_gen_image_parts()[stage.part].prefixes[0]);
        s.work    = (double) card.measure(graphs); // with the places of the weights that go ahead
        s.sends   = (int) graphs.size();
        s.compute = seconds;
        if (kept > 0.0 && kept + s.work <= gpu.room) { // these tokens are computed in the first step only
            s.state   = kept;
            s.compute = seconds * again / all;
        }
        s.sent = s.lacks(gpu);
        if (s.end(gpu, mtmd_split_cards::ahead()) < t_best) {
            t_best = s.end(gpu, mtmd_split_cards::ahead());
            best   = s;
        }
    }
    n_chunks = 1;
    return best;
}

bool mtmd_gen_image_runner::together_sends_less() {
    const char * o = llama_moe_get_opt("media-passes");
    if (o && atoi(o) == 0) {
        return false;
    }
    std::vector<std::vector<std::string>> prefixes;
    for (const auto & p : mtmd_gen_image_parts()) {
        prefixes.push_back(p.prefixes);
    }
    const size_t one = card.sent(model, prefixes, stage.part, stage.graphs);
    const size_t all = one == 0 ? 0 : card.sent(model, prefixes, stage.part, stage.together);
    if (one == 0 || all == SIZE_MAX) {
        return false; // nothing waits in RAM, or no room
    }
    const bool less = one == SIZE_MAX || all < one * stage.graphs.size();
    LOG_INF("%s: DECISION media_passes: %s, a step sends %.1f MiB of weights when each matrix serves its %zu passes at once, %s one after the other\n", __func__,
            less ? "at once" : "one after the other", all / 1048576.0, stage.graphs.size(),
            one == SIZE_MAX ? "no room" : (std::to_string(one * stage.graphs.size() / 1048576) + " MiB").c_str());
    return less;
}

template <typename T> void mtmd_gen_image_runner::set_lanes(T & g) const {
    if (!lanes) {
        return;
    }
    const auto used = lanes->active(); // the graph knows only those
    g.make_room(used.size());
    for (size_t j : used) {
        g.lanes.push_back({ &lanes->weights_of(j), lanes->borders[j] });
    }
    g.place = [this, used](size_t i, ggml_tensor * t) { lanes->place(used[i], t); };
}

// those that hold the weights since the start, else new ones
void mtmd_gen_image_runner::open_lanes() {
    const bool cells = by_cells();
    split.reset();
    if (!lanes && home) {
        lanes     = std::move(home);
        from_home = true;
    } else if (!lanes) {
        lanes = std::make_unique<mtmd_lane_cards>(cards->all, backends.backend_cpu);
        lanes->set_weights(weights, stays ? all_prefixes() : mtmd_gen_image_parts()[stage.part].prefixes, card.ahead);
    }
    lanes->what  = cells ? "parts of the frames" : "token rows";
    lanes->apart = cells;
    lanes->kept.assign(lanes->n_cards(), 0);
}

bool mtmd_gen_image_runner::fit_rows(const std::vector<int> & to) {
    open_lanes();
    lanes->borders = to;
    int rows = 1; // of the largest part
    std::vector<double> room;
    for (size_t j = 0; j < to.size(); j++) {
        rows = std::max(rows, to[j] - (j == 0 ? 0 : to[j - 1]));
        room.push_back(lanes->has(j));
    }
    return fit_pieces(rows, 1, room, [&](bool places) { return lanes->needs(whole_step(), places); });
}

std::vector<gpu_share> mtmd_gen_image_runner::network_on_rows(const std::vector<double> & seconds, const std::vector<int> & to) {
    fit_rows(to); // without room the planner gives the GPU fewer rows
    auto res = lanes->report();
    for (size_t j : lanes->active()) {
        res[j].compute = seconds[j] * (to[j] - (j == 0 ? 0 : to[j - 1])) / to.back();
        res[j].crosses = 2.0 * 2.0 * sizeof(ggml_fp16_t) * model.hparams.n_embd * model.hparams.n_layer * mtmd_rows_sent(to, stage.tokens); // keys and values, there and back
    }
    return res;
}

// the parts of the matrices with the first choice of the stage that has room
bool mtmd_gen_image_runner::fit_matrices(const std::vector<int> & to) {
    if (split && split_to == to) { // as the planner asked for last
        stage.i_choice = split_choice;
        n_chunks       = split_pieces;
        return true;
    }
    lanes.reset();
    split.reset();
    std::vector<ggml_backend_t> used;
    std::vector<float> shares;
    for (size_t j = 0; j < to.size(); j++) {
        if (const int own = to[j] - (j == 0 ? 0 : to[j - 1]); own > 0) {
            used.push_back(cards->all[j]);
            shares.push_back((float) own / to.back());
        }
    }
    const char * o = llama_moe_get_opt("media-passes");
    for (size_t i = stage.i_choice; used.size() > 1 && i < stage.choices.size() && !stage.choices[i].cpu; i++) {
        const choice & c = stage.choices[i];
        if (c.kept || !c.weights || c.n_chunks > 1 || (c.together && o && atoi(o) == 0)) {
            continue; // shortcut: the rows of the text are computed in each step, they are few; keep them when long texts come
        }
        // shortcut: the split tells whether its graph has room, not how much is missing: 1, 2, 4, 12 pieces are tried, then the most
        const bool fits = fit_pieces(rows_of(c), i == stage.i_choice ? stage.least : 1, { 1.0 }, [&](bool places) {
            split = std::make_unique<mtmd_split_cards>(used, shares, backends.backend_cpu); // the graphs ask for it
            split->waits = card.ahead;
            const bool ok = split->prepare(weights, mtmd_gen_image_parts()[stage.part].prefixes[0], model.hparams.n_embd / model.hparams.n_head, stage.graphs_of(c), places);
            return std::vector<double>{ ok ? 1.0 : 2.0 };
        });
        if (fits && (!c.together || split->sent() > 0)) {
            stage.i_choice = split_choice = i;
            split_pieces   = n_chunks;
            split_to       = to;
            return true;
        }
    }
    split.reset();
    n_chunks = 1;
    return false;
}

std::vector<gpu_share> mtmd_gen_image_runner::network_on_matrices(const std::vector<double> & seconds, const std::vector<int> & to) {
    const size_t first = stage.i_choice;
    std::vector<gpu_share> res;
    if (fit_matrices(to)) {
        res.resize(to.size());
        for (size_t j = 0, i = 0; j < to.size(); j++) {
            if (const int own = to[j] - (j == 0 ? 0 : to[j - 1]); own > 0) {
                res[j]         = split->report(i++);
                res[j].compute = seconds[j] * own / to.back();
            }
        }
    }
    stage.i_choice = first;
    return res;
}

double mtmd_gen_image_runner::cells_beyond() {
    const size_t n = cards->all.size();
    auto effort = [&](const std::vector<int> & to) {
        fit_cells(to); // the graph reads the frames that are kept
        const auto of_gpu = lanes->effort(stage.graphs.back());
        return std::accumulate(of_gpu.begin(), of_gpu.end(), 0.0);
    };
    std::vector<int> even;
    for (size_t j = 0; j < n; j++) {
        even.push_back((int) (stage.cells * (j + 1) / n));
    }
    return (effort(even) / effort(std::vector<int>(n, stage.cells)) - 1.0) * stage.cells / (2.0 * (n - 1));
}

// what the groups of frames give to the next one lies beside the graph on each GPU, else in RAM
bool mtmd_gen_image_runner::fit_cells(const std::vector<int> & to) {
    open_lanes();
    lanes->borders = to;
    const auto on = cards_now();
    const auto used = lanes->active();
    for (bool in_ram : { false, true }) {
        lanes->kept.assign(lanes->n_cards(), 0);
        history = {};
        kept_parts.reset();
        if (stage.make_kept) {
            kept_parts = std::make_unique<kept_tensors>();
            for (size_t i = 0; i < used.size(); i++) {
                history.ctx.push_back(kept_parts->add(model.cbx_tensors.size()));
            }
            history.in_ram = in_ram;
            stage.graphs.back()();
            history.ctx.clear();
            for (size_t i = 0; i < used.size(); i++) {
                ggml_backend_dev_t dev = ggml_backend_get_device(on[i]);
                ggml_context *     ctx = kept_parts->ctx[i].get();
                lanes->kept[used[i]] = in_ram ? 0 : mtmd_pool_hold::bytes(dev, ctx);
                kept_parts->no_places.push_back(std::make_unique<mtmd_no_place>(in_ram ? ggml_backend_dev_host_buffer_type(dev) : ggml_backend_dev_buffer_type(dev), ctx));
            }
        }
        if (lanes->measure(stage.graphs.back(), /* whole */ true)) {
            return true;
        }
        if (!stage.make_kept) {
            break;
        }
    }
    return false;
}

std::vector<gpu_share> mtmd_gen_image_runner::stage_on_cells(const std::vector<double> & seconds, const std::vector<int> & to, double beyond) {
    fit_cells(to);
    auto res = lanes->report();
    const auto used = lanes->active();
    std::vector<bool> takes(to.size(), false);
    for (size_t j : used) {
        takes[j] = true;
    }
    for (size_t j : used) {
        res[j].compute = seconds[j] * (to[j] - (j == 0 ? 0 : to[j - 1]) + beyond * mtmd_neighbours(takes, j)) / to.back();
        res[j].sends   = 0;
    }
    return res;
}

bool mtmd_gen_image_runner::take_lanes(const std::vector<int> & to) {
    const bool cells = by_cells();
    if (!(cells ? fit_cells(to) : fit_rows(to))) {
        return false;
    }
    const auto & build = cells ? stage.graphs.back() : whole_step();
    if (from_home ? !lanes->stands() : !lanes->lay(build)) {
        return false;
    }
    from_home = stays;
    return !kept_parts || kept_parts->take(cards_now(), history.in_ram);
}

double mtmd_gen_image_runner::bytes_in_ram(int part) const {
    const std::string & prefix = mtmd_gen_image_parts()[part].prefixes[0];
    double res = 0.0;
    for (const auto & [name, t] : model.cbx_tensors) {
        if (name.rfind(prefix, 0) == 0) {
            if (!t->buffer || model.drive_offsets.count(name)) {
                return 0.0;
            }
            res += ggml_nbytes(t);
        }
    }
    return res;
}

std::pair<int, int> mtmd_gen_image_runner::rows_of_a_step() const {
    std::pair<int, int> res = { 0, 0 };
    for (const auto & [all, before] : stage.tokens) {
        res.first  += all - before;
        res.second += all;
    }
    return res;
}

std::vector<gpu_now> mtmd_gen_image_runner::gpus_now() const {
    std::vector<gpu_now> res;
    for (ggml_backend_t b : cards->all) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        // shortcut: each link alone; measure them together when GPUs share one (chipset slots)
        res.push_back({ ggml_backend_dev_name(dev), std::max(1.0, llama_link_gbs_fork(dev) * 1e9), (double) (home ? llama_layer_pool_front_fork(dev) : llama_layer_pool_room_fork(dev)) });
    }
    return res;
}

// the ways to share a step of the network
gpu_job mtmd_gen_image_runner::network_job(const std::vector<gpu_now> & now) {
    const double bytes = bytes_in_ram(stage.part);
    gpu_job job;
    job.name   = "a step of the " + std::string(is_video() ? "clip" : "picture") + " network with " + std::to_string(model.hparams.n_layer) + " layers and " + std::to_string((int) (bytes / 1048576.0)) + " MiB";
    job.pieces = rows_of_a_step().second;
    job.size   = job.pieces;
    job.runs   = n_steps;
    job.share  = true;
    job.key    = (home ? "in its places, " : stays ? "to place, " : "") + std::to_string(n_steps) + " steps";
    for (const auto & [n, before] : stage.tokens) {
        job.key += ", " + std::to_string(n) + " rows with " + std::to_string(before) + " of text";
    }
    job.time = [this](const std::vector<size_t> & gpus) { return time_network(gpus); };

    double load = 0.0; // the weights of the other GPUs, once: the longest way, they load at once. No request pays for what the start places
    for (size_t j = 1; !stays && j < now.size(); j++) {
        load = std::max(load, std::min(bytes, now[j].room) / now[j].link);
    }
    if (!home) {
        job_way w;
        w.name   = "one GPU";
        w.costs  = mtmd_costs_one;
        w.report = [this, now, bytes](const std::vector<double> & seconds, std::vector<int> &) {
            lanes.reset();
            split.reset();
            std::vector<gpu_share> res(now.size());
            res[0] = network_on_one(seconds[0], bytes, now[0]);
            return res;
        };
        job.ways.push_back(w);
    }
    for (bool at_passes : { true, false }) {
        if ((is_sd() && !at_passes) || (at_passes && stage.tokens.size() < 2)) {
            continue;
        }
        const double keys = at_passes ? 0.0 : 2.0 * sizeof(ggml_fp16_t) * model.hparams.n_embd * model.hparams.n_layer * job.pieces;
        job_way w;
        w.name   = at_passes ? "each pass on one GPU" : "token rows";
        w.once   = load;
        w.costs  = [this, now, keys](std::vector<double> seconds) {
            for (size_t j = 0; from_home && j < seconds.size(); j++) {
                seconds[j] = lanes->has_weights(j) ? seconds[j] : 0.0;
            }
            return mtmd_costs_rows(seconds, now, keys);
        };
        w.report = [this, at_passes](const std::vector<double> & seconds, std::vector<int> & to) {
            mtmd_cut_rows(to, stage.tokens, at_passes);
            return network_on_rows(seconds, to);
        };
        w.split  = [this](const std::vector<int> & to) { return take_lanes(to); };
        job.ways.push_back(w);
    }
    const int64_t d_head = model.hparams.n_embd / model.hparams.n_head;
    double cut = 0.0, sums = 0.0; // bytes of the matrices that can be cut, and of the partial sums behind them in a step
    for (const auto & [name, t] : weights) {
        if (name.rfind(mtmd_gen_image_parts()[stage.part].prefixes[0], 0) == 0) {
            const int axis = mtmd_split_rule_of(t->name, t->ne[0], d_head, ggml_blck_size(t->type)).axis;
            cut  += axis < 0 ? 0.0 : (double) ggml_nbytes(t);
            sums += axis == 0 && ggml_n_dims(t) == 2 ? (double) t->ne[1] * sizeof(float) * job.pieces : 0.0;
        }
    }
    if (!home && cut == 0.0) {
        LOG_WRN("%s: no matrix of this network is known to mtmd_split_rule_of: they are not cut over the GPUs\n", __func__);
    }
    if (!home && cut > 0.0) { // the last one: its graphs hold memory until it is taken or left
        job_way w;
        w.name   = "matrices";
        w.once   = load;
        w.costs  = [this, now, bytes, cut, sums](const std::vector<double> & seconds) {
            lanes.reset();
            split.reset();
            const double work = network_on_one(1.0, bytes, now[0]).work;
            return mtmd_costs_matrices(seconds, now, bytes, cut, sums, work, stage.graphs.size());
        };
        w.report = [this](const std::vector<double> & seconds, std::vector<int> & to) { return network_on_matrices(seconds, to); };
        w.split  = [this](const std::vector<int> & to) {
            stage.one_card = false; // without room in a step the next choice is tried
            return fit_matrices(to) && split->place();
        };
        job.ways.push_back(w);
    }
    return job;
}

// the ways to share the encoder or the decoder
gpu_job mtmd_gen_image_runner::cells_job(const std::vector<gpu_now> & now) {
    gpu_job job;
    job.name   = std::string(stage.part == ENCODER ? "the encoder" : "the decoder") + " of the " + std::string(is_video() ? "clip" : "picture") + " network with " + std::to_string(model.hparams.n_layer) + " layers";
    job.key    = (from_home || home ? "in its places, " : "") + stage.shape;
    job.pieces = stage.cells;
    job.share  = true;
    auto beyond = std::make_shared<double>(-1.0);
    for (bool one : { true, false }) {
        job_way w;
        w.name   = one ? "one GPU" : "a part of every frame on each GPU";
        w.costs  = [this, now, one, beyond](std::vector<double> seconds) {
            if (*beyond < 0.0) {
                *beyond = cells_beyond();
            }
            for (size_t j = 0; from_home && j < seconds.size(); j++) {
                seconds[j] = lanes->has_weights(j) ? seconds[j] : 0.0;
            }
            return one ? mtmd_costs_one(seconds) : mtmd_costs_cells(seconds, stage.cells, *beyond);
        };
        w.report = [this, beyond](const std::vector<double> & seconds, std::vector<int> & to) { return stage_on_cells(seconds, to, *beyond); };
        if (!one) {
            w.split = [this](const std::vector<int> & to) { return take_lanes(to); };
        }
        job.ways.push_back(w);
    }
    return job;
}

// Before the first request, while the weights come from the drive: the planner times the network on each GPU, which also loads its kernels and opens the memory pool of each GPU
void mtmd_gen_image_runner::time_cards(running next) {
    if (is_magi()) { return; } // plan_units() times one of its layers
    const char * o = llama_moe_get_opt("media-split");
    if (!card.layered() || bytes_in_ram(NETWORK) == 0.0) {
        return;
    }
    leave();
    cards = std::make_unique<mtmd_cards>(backends.backend);
    card.close();
    stage   = std::move(next);
    weights = model.cbx_tensors;
    auto now = gpus_now();
    if (o && atoi(o) == 0) {
        now.resize(1);
    }
    const auto   job = network_job(now);
    const double t0  = ggml_time_us() / 1e6;
    std::string  say;
    double       least = INFINITY; // each GPU gets a part of the rows and still needs every layer
    const auto   seconds = llama_gpu_planner_fork().time(job, now, mtmd_split_cards::ahead(), /* waits */ false);
    for (size_t j = 0; j < seconds.size(); j++) {
        char buf[96];
        snprintf(buf, sizeof(buf), "%s%s %.0f ms", j == 0 ? "" : ", ", now[j].name.c_str(), 1e3 * seconds[j]);
        say += buf;
        least = seconds[j] > 0.0 ? std::min(least, seconds[j] / (seconds.size() * stage.graphs.size())) : least;
    }
    LOG_INF("%s: %s, all of it on one GPU: %s; timed in %.1f s\n", __func__, job.name.c_str(), say.c_str(), ggml_time_us() / 1e6 - t0);
    pick_layers(std::isinf(least) ? 0.0 : least);
    leave();
    stage = {};
    layouts.clear();
    n_text.clear();
    llama_layer_pool_room_fork(ggml_backend_get_device(backends.backend)); // opens the pool again: the first request finds it
}

// --moe media-split=0 (steps), media-frames=0 (encoder and decoder): one GPU; =1 matrices, =2 token rows, media-frames=1 parts of the frames: in any case
static ggml_context_ptr magi_context(size_t n_tensors) { return ggml_context_ptr(ggml_init({ ggml_tensor_overhead() * (n_tensors + 1), nullptr, true })); }

std::vector<double> mtmd_gen_image_runner::time_units(const std::vector<size_t> & gpus, int n_clip) {
    const auto large = magi_large();
    const auto from  = std::find_if(large.begin(), large.end(), [&](int il) { return model.rolling.count(il) == 0; }); // one that lies in RAM
    std::vector<double> res;
    for (size_t j : gpus) {
        res.push_back(0.0);
        if (from == large.end()) { continue; }
        mtmd_backends on(ggml_backend_get_device(cards->all[j]), n_threads, model.max_nodes, nullptr, nullptr);
        const auto ctx = magi_context(model.cbx_tensors.size());
        magi_unit place;
        place.on.push_back({ j, magi_place(ctx.get()) });
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), on.backend));
        if (!buf) { continue; }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        send_layer(place, *from);
        ggml_backend_sched_t sched = on.sched.get();
        double best = INFINITY;
        for (int i = 0; i < 3; i++) { // the first one loads the kernels
            mtmd_pool_lease lease;
            ggml_backend_sched_reset(sched);
            ggml_cgraph * gf = on.alloc_graph([&]() { return build_unit(place, sched, on.backend, n_clip, *from); }, lease);
            if (!gf) { break; }
            for (const char * name : { "inp_rows", "inp_cos", "inp_sin" }) {
                ggml_tensor * t = ggml_graph_get_tensor(gf, name);
                const std::vector<float> values(ggml_nelements(t), 0.5f);
                ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
            }
            const int64_t t0 = ggml_time_us();
            if (mtmd_compute(sched, gf) != GGML_STATUS_SUCCESS) { break; }
            if (i > 0) { best = std::min(best, (ggml_time_us() - t0) / 1e6); }
        }
        ggml_backend_sched_reset(sched);
        res.back() = std::isinf(best) ? 0.0 : best * large.size();
    }
    graph.reset();
    return res;
}

void mtmd_gen_image_runner::plan_units() {
    const auto & all = stage.choices;
    const bool both = std::any_of(all.begin(), all.end(), [](const choice & c) { return c.shared; }) && std::any_of(all.begin(), all.end(), [](const choice & c) { return c.units > 0 && !c.shared; });
    if (stage.one_card || !both) { return; }
    stage.one_card = true; // asked once
    leave();
    if (!cards) { cards = std::make_unique<mtmd_cards>(backends.backend); }
    card.close(); // its room goes back to the pool of the GPU
    const auto now   = gpus_now();
    const auto large = magi_large();
    const int  n     = stage.tokens[0].first, n_clip = n - sound_rows() - h3.n_text;
    const double each = magi_bytes(ggml_backend_get_device(backends.backend)), row = (double) n * model.hparams.n_embd * sizeof(float);
    gpu_job job;
    job.name   = "a step of a network with " + std::to_string(large.size()) + " large layers of " + std::to_string((int) (each / 1048576.0)) + " MiB";
    job.pieces = (int) large.size();
    job.size   = n;
    job.runs   = n_steps;
    job.key    = std::to_string(n) + " rows, " + std::to_string(n_steps) + " steps";
    job.time   = [this, n_clip](const std::vector<size_t> & gpus) { return time_units(gpus, n_clip); };
    // crossing: a half of the rows gives a half of what the experts read and gets as much of what they answer, about as wide as the network. work: two places where layers land, and the graph
    job.ways   = mtmd_ways_of_layers(job.pieces, each * large.size(), row * mtmd_graph_magi::n_streams, row, 2.0 * each);
    const job_plan & plan = llama_gpu_planner_fork().plan(job, now, mtmd_split_cards::ahead(), /* waits */ false);
    if (plan.ways.empty() || std::isinf(plan.taken().seconds) || *std::min_element(plan.seconds.begin(), plan.seconds.end()) <= 0.0) {
        LOG_WRN("%s: a layer could not be timed on each GPU, they share the layers\n", __func__);
        return;
    }
    LOG_INF("%s: DECISION media_split: %s\n", __func__, job_say(job, plan, now).c_str());
    const bool shared = job.ways[plan.way].name == MTMD_LAYERS_SHARED;
    layer_seconds = plan.taken().seconds / large.size();
    std::stable_partition(stage.choices.begin(), stage.choices.end(), [&](const choice & c) { return c.units > 0 && c.shared == shared; });
    if (!all_steps) { // the end of the steps tells the planner what they took
        claim_job = job.name, claim_way = job.ways[plan.way].name, claim_size = job.size;
        claim = plan.taken().seconds;
        alone = plan.seconds[0];
    }
}

bool mtmd_gen_image_runner::enter_plan(int n_before) {
    const bool   cells   = by_cells();
    const char * o       = llama_moe_get_opt(cells ? "media-frames" : "media-split");
    const int    hand    = o ? atoi(o) : -1;
    if (is_magi() && stage.part == NETWORK) {
        plan_units();
        return false; // its GPUs share the layers by themselves
    }
    if (is_music() && !(is_ace() && stage.part == NETWORK)) {
        return false; // shortcut: the sound decoders and Stable Audio run on one GPU
    }
    if (!cells && stage.tokens.empty()) {
        return false; // the small network that turns rows of text into rows of a video network (LTX, MiniMax H3): it takes milliseconds
    }
    if (one_wins || stage.one_card || hand == 0 || !card.layered() || (cells && (stage.choices[0].cpu || !vae_by_cells)) || bytes_in_ram(stage.part) == 0.0) {
        return false;
    }
    if (!home && (settled || (stays && cells))) {
        return false; // shortcut: the start placed the network on one GPU, then encoder and decoder are only there too; plan both jobs together when links are too slow for the network alone
    }
    stage.one_card = true; // asked once
    leave();
    if (!cards) {
        cards = std::make_unique<mtmd_cards>(backends.backend);
    }
    if (cards->all.size() < 2) {
        return false;
    }
    if (!home) {
        card.close(); // its room goes back to the pool of the GPU
    }
    weights = model.cbx_tensors;
    const bool at_home = (bool) home;
    const auto now     = gpus_now();
    auto       job     = cells ? cells_job(now) : network_job(now);
    if (hand > 0) {
        const bool matrices = !cells && hand == 1;
        job.ways.erase(std::remove_if(job.ways.begin(), job.ways.end(), [&](const job_way & w) { return !w.split || (w.name == "matrices") != matrices; }), job.ways.end());
        job.key += ", way " + std::to_string(hand);
    }
    if (!job.ways.empty()) {
        const job_plan & plan = llama_gpu_planner_fork().plan(job, now, mtmd_split_cards::ahead(), /* waits */ false);
        if (plan.used == 1) {
            LOG_INF("%s: DECISION %s: %s%s\n", __func__, cells ? "media_frames" : "media_split", job_say(job, plan, now).c_str(), hand > 0 ? " (set by hand)" : "");
        }
        if (!plan.ways.empty() && !std::isinf(plan.taken().seconds)) {
            if (!job.ways[plan.way].split) {
                return false;
            }
            if (job.ways[plan.way].split(plan.taken().to)) {
                if (!at_home && from_home && n_before < 2) { // the start: the plan of the requests, which find the weights in their places
                    leave();
                    stage.one_card = false;
                    return enter_plan(n_before + 1);
                }
                claim_job = job.name, claim_way = job.ways[plan.way].name, claim_size = job.size;
                claim = cells || (all_steps && plan.used > 1) ? 0.0 : plan.taken().seconds; // the start checks it once: the second network is as large as the first one
                alone = cells || !plan.timed ? alone : plan.seconds[0];
                return true;
            }
            LOG_WRN("%s: SLOW: the GPUs have no room for %s after all\n", __func__, job.name.c_str());
        }
    }
    split.reset();
    stage.i_choice = 0;
    stage.least    = 1;
    stage.one_card = true;
    n_chunks       = 1;
    if (at_home && !cells && n_before < 2) {
        LOG_WRN("%s: SLOW: this request needs more room than the start kept, the weights are laid out again\n", __func__);
        leave();
        drop_home();
        settled        = false;
        stage.one_card = false;
        const bool several = enter_plan(n_before + 1);
        settled = !several; // the next requests stay on one GPU then
        return several;
    }
    return false;
}

bool mtmd_gen_image_runner::enter_pair() {
    const auto build = std::exchange(stage.pair, nullptr); // asked once
    const char * o = llama_moe_get_opt("media-split");
    if (!build || (o && atoi(o) == 0) || !card.layered() || home) {
        return false;
    }
    leave();
    cards = std::make_unique<mtmd_cards>(backends.backend);
    if (cards->all.size() < 2) {
        return false;
    }
    card.close(); // its room goes back to the pool of the GPU
    weights = model.cbx_tensors;
    lanes   = std::make_unique<mtmd_lane_cards>(std::vector<ggml_backend_t>(cards->all.begin(), cards->all.begin() + 2), backends.backend_cpu);
    lanes->apart   = stage.pair_apart;
    lanes->borders = stage.pair_apart ? std::vector<int>{ stage.pair_rows, 2 * stage.pair_rows } : std::vector<int>{ stage.pair_rows / 2, stage.pair_rows };
    lanes->set_weights(weights, mtmd_gen_image_parts()[stage.part].prefixes, card.ahead);
    if (stage.pair_keeps) { // each card keeps the history of its own part
        lanes->kept.assign(2, 0);
        history    = {};
        kept_parts = std::make_unique<kept_tensors>();
        for (int i = 0; i < 2; i++) { history.ctx.push_back(kept_parts->add(model.cbx_tensors.size())); }
        build();
        history.ctx.clear();
        for (int i = 0; i < 2; i++) {
            ggml_backend_dev_t dev = ggml_backend_get_device(cards->all[i]);
            ggml_context *     ctx = kept_parts->ctx[i].get();
            lanes->kept[i] = mtmd_pool_hold::bytes(dev, ctx);
            kept_parts->no_places.push_back(std::make_unique<mtmd_no_place>(ggml_backend_dev_buffer_type(dev), ctx));
        }
    }
    if (lanes->measure(build, /* whole */ true) && lanes->lay(build) && (!kept_parts || kept_parts->take({ cards->all[0], cards->all[1] }, false))) {
        LOG_INF("%s: DECISION media_split: %s: each of two GPUs computes %s of a step\n", __func__, mtmd_gen_image_parts()[stage.part].name, stage.pair_keeps ? "a run of frames" : stage.part == NETWORK ? "a tile" : stage.pair_apart ? "a pass" : "half of the rows");
        return true;
    }
    leave();
    return false;
}

bool mtmd_gen_image_runner::enter_choice() {
    if (enter_pair()) {
        return true;
    }
    if (stage.choices.empty()) {
        return false; // two GPUs or not at all
    }
    if (enter_plan()) {
        return true;
    }
    const auto & part   = mtmd_gen_image_parts()[stage.part];
    for (; stage.i_choice < stage.choices.size(); stage.i_choice++, stage.least = 1) {
        const choice & c = stage.choices[stage.i_choice];
        leave();
        card.on_cpu = c.cpu;
        const bool layered = card.layered();
        const bool pooled  = card.pooled() || layered;
        if ((!pooled || layered) && !c.cpu && !c.weights) {
            continue; // where the weights are does not depend on the choice, so it was tried already
        }
        if (layered && c.n_chunks > 1 && !stage.tokens.empty()) {
            continue; // the first one found its number of pieces. shortcut: beside a chat model 1, 4 and 16 are tried; compute them when its pool tells what it can give
        }
        n_chunks = c.n_chunks;
        const bool with_weights = pooled && !layered && c.weights;
        if (c.cpu) {
            if (stage.i_choice > 0 && std::getenv("SPARKY_ROOM_BESIDE")) { // other models of the server can go: it reads this line and asks again
                LOG_ERR("NO ROOM ON THE CARD beside other models for the work memory of the %s\n", part.name);
                throw std::runtime_error("no room on the card beside other models");
            }
            drop_home();
            card.lift();
            LOG_ERR("CPU FALLBACK: the card has no room for the work memory of the %s: slow\n", part.name);
            if (const char * strict = std::getenv("LLAMA_STRICT_FORK"); strict && std::atoi(strict) != 0) { GGML_ABORT("CPU FALLBACK, see the line above (LLAMA_STRICT_FORK)"); }
        }

        mtmd_stage s;
        s.name    = part.name;
        s.n_calls = part.n_calls;
        weights   = model.cbx_tensors;
        if (with_weights) {
            if (!card.parts.count(part.name)) {
                card.add_weights(part.name, model, part.prefixes);
            }
            for (const auto & [name, t] : card.parts.at(part.name).tensors) {
                weights[name] = t;
            }
            s.weights = card.bytes(part.name);
        } else if (!layered) {
            read_to_ram(part.prefixes[0]);
        }
        if (c.kept) {
            ggml_init_params params = {
                /*.mem_size   =*/ ggml_tensor_overhead() * (model.cbx_tensors.size() + 2 * model.hparams.n_layer * layouts.size()),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            auto & kept = card.parts["kept"];
            kept.ctx.reset(ggml_init(params));
            stage.make_kept(kept.ctx.get());
            const size_t n_kept = card.bytes("kept");
            history.in_ram = c.kept_ram;
            if (c.kept_ram) {
                buf_kept.reset(ggml_backend_alloc_ctx_tensors_from_buft(kept.ctx.get(), ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends.backend))));
                if (!buf_kept) {
                    continue;
                }
                LOG_INF("%s: %s: %.1f MiB of state lie in RAM\n", __func__, part.name, n_kept / 1048576.0);
            }
            s.kept = card.bytes("kept");
        }
        auto smaller = [&](int least) { // the fewest pieces of the rows that have room
            const double room = (double) llama_layer_pool_room_fork(ggml_backend_get_device(backends.backend)) - s.kept;
            return layered && !stage.tokens.empty() &&
                fit_pieces(rows_of(c), least, { room }, [&](bool places) { return std::vector<double>{ (double) card.measure(stage.graphs_of(c), places) }; });
        };
        if (layered && !stage.tokens.empty() && !smaller(stage.least)) {
            continue;
        }
        if (c.together && (!layered || !together_sends_less())) {
            continue;
        }
        bool whole = true;
        if (layered) {
            std::vector<std::vector<std::string>> prefixes;
            for (const auto & p : mtmd_gen_image_parts()) {
                prefixes.push_back(p.prefixes);
            }
            if (home && !card.stands(model, part.prefixes, stage.graphs_of(c))) {
                LOG_WRN("%s: SLOW: the %s needs more room than the start kept, the weights are laid out again\n", __func__, part.name);
                drop_home();
                settled = false;
            }
            if (stage.part == DECODER) {
                // when the decoder needs a new layout the network has done its work: 6.6 GB of it took 0.26 s of a decode of 0.56 s (Qwen-Image-2.1 behind steps on
                // two cards). A layout that has room for the decoder stays, with the network in it
                prefixes[NETWORK].clear();
                prefixes[NETWORK_HIGH].clear();
                prefixes[ENCODER].clear();
            }
            if (stage.part == TEXT && !home) {
                // the network comes next, its own stage lays it out: with two GPUs it went to the first one for the rows of the text and then once more for both
                prefixes[NETWORK].clear();
                prefixes[NETWORK_HIGH].clear();
            }
            bool laid = card.lay(model, prefixes, stage.part, stage.graphs_of(c), whole);
            while (!laid && smaller(n_chunks + 1)) { // it takes more beside the weights than it was measured with
                laid = card.lay(model, prefixes, stage.part, stage.graphs_of(c), whole);
            }
            if (!laid) {
                continue;
            }
        }
        s.work = pooled ? card.measure(stage.graphs_of(c)) : 0;

        const int64_t t_start = ggml_time_ms();
        const bool    others  = stages.has_others(part.name);
        const auto    plan    = stages.enter(s, "kept", stage.alone);
        if (plan.mode == MTMD_STAGE_CPU && s.weights + s.kept > 0) {
            stage.alone = true; // the others are gone
            continue;
        }
        if (pooled) {
            LOG_INF("%s: %s: %.1f MiB of weights, %.1f MiB of state, %.1f MiB of work%s, %d ms\n", __func__, part.name, s.weights / 1048576.0, s.kept / 1048576.0,
                    s.work / 1048576.0, !others ? "" : plan.mode == MTMD_STAGE_STAY && !stage.alone ? ", beside the stages before" : ", in the place of the stages before",
                    (int) (ggml_time_ms() - t_start));
        }
        if (n_chunks > 1) {
            LOG_WRN("%s: SLOW: the card has no room for the work memory of the %s in one piece, its layers run in %d parts\n", __func__, part.name, n_chunks);
        }
        if (layered && !whole) {
            size_t here = 0, all = 0;
            for (const auto & [name, t] : model.cbx_tensors) {
                if (std::any_of(part.prefixes.begin(), part.prefixes.end(), [&](const std::string & p) { return name.rfind(p, 0) == 0; })) {
                    all  += ggml_nbytes(t);
                    here += ggml_backend_buffer_is_host(t->buffer) ? 0 : ggml_nbytes(t);
                }
            }
            if (said != std::make_pair(std::string(part.name), here)) { // a stage may come once for each group of frames and each tile
                said = { part.name, here };
                LOG_WRN("%s: SLOW: %.1f of the %.1f MiB of weights of the %s stay on the card, %.1f MiB are sent for each of its graphs\n", __func__,
                        here / 1048576.0, all / 1048576.0, part.name, (all - here) / 1048576.0);
            }
        }
        if (pooled && !layered && !with_weights) {
            LOG_WRN("%s: SLOW: the pool has no room for the weights of the %s, they are copied for each of its graphs\n", __func__, part.name);
        }
        return true;
    }
    leave();
    return false;
}

void mtmd_gen_image_runner::read_to_ram(const std::string & prefix) {
    std::vector<std::pair<ggml_tensor *, size_t>> tensors;
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (model.drive_offsets.size() + 1),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_ram.reset(ggml_init(params));
    for (const auto & [name, offset] : model.drive_offsets) {
        if (name.rfind(prefix, 0) == 0) {
            ggml_tensor * t = ggml_dup_tensor(ctx_ram.get(), model.cbx_tensors.at(name));
            ggml_set_name(t, name.c_str());
            weights[name] = t;
            tensors.emplace_back(t, offset);
        }
    }
    if (tensors.empty()) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backends.backend);
    buf_ram.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_ram.get(), ggml_backend_dev_host_buffer_type(dev)));
    if (!buf_ram) {
        throw std::runtime_error("no memory for the weights of a stage");
    }
    ggml_backend_buffer_set_usage(buf_ram.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    model.parts->read(tensors, dev);
}

//
// the graphs of the stages
//

std::unique_ptr<mtmd_graph_vae> mtmd_gen_image_runner::make_vae(const mtmd_gen_image_weights & weights, mtmd_gen_image_history * history) const {
    if (is_flux() || is_ideogram() || (is_z_image() && !is_ming()) || is_moss_image() || is_kandinsky_sr() || is_sd() || is_idol() || is_kandinsky3d() || is_hunyuan3d()) {
        auto g = std::make_unique<mtmd_graph_flux_vae>(weights);
        if (sees_noise) { g->encoder = "vae.encoder.noisy"; }
        return g;
    }
    if (is_seedvr2()) {
        return std::make_unique<mtmd_graph_seedvr2_vae>(weights, history);
    }
    if (is_ltx()) {
        return std::make_unique<mtmd_graph_ltx_vae>(weights, history);
    }
    if (is_h3()) {
        return std::make_unique<mtmd_graph_h3_vae>(weights);
    }
    return std::make_unique<mtmd_graph_wan_vae>(weights, history);
}

mtmd_gen_image_layout mtmd_gen_image_runner::layout_of(const std::vector<int32_t> & slots, const std::vector<std::pair<int, int>> & sizes) const {
    if (!text_changes()) {
        return mtmd_gen_image_layout_build(slots, sizes);
    }
    if (sizes.size() > 1 && !takes_refs()) {
        throw std::runtime_error("pictures to edit are not supported with Krea 2, Z-Image, MOSS-Image and Stable Diffusion");
    }
    if (takes_refs()) {
        auto of_all = (is_ideogram() ? mtmd_gen_image_layout_ideogram : mtmd_gen_image_layout_refs)((int) slots.size(), sizes);
        of_all.cols = sizes.back().second;
        if (is_flux3()) { // all positions count in halves, and a given picture stands before the text: at -1, -2, ...
            for (int & place : of_all.pos[2]) { place *= 2; }
            for (size_t i = 0; i < of_all.which.size(); i++) { if (of_all.which[i] > 0) { of_all.pos[2][i] = -of_all.which[i] / 5; of_all.n_given++; } }
            of_all.which.clear();
        }
        return of_all;
    }
    auto res = (is_ming() ? mtmd_gen_image_layout_ming : is_z_image() ? mtmd_gen_image_layout_z_image : is_moss_image() ? mtmd_gen_image_layout_moss_image : mtmd_gen_image_layout_flux)((int) slots.size(), sizes[0].first, sizes[0].second);
    res.cols = sizes[0].second;
    return res;
}

ggml_cgraph * mtmd_gen_image_runner::build_vae(bool encode, int width, int height, int n_frames, bool first, int n_ahead, int n_clips) {
    auto g = make_vae(weights, kept_parts || card.parts.count("kept") ? &history : nullptr);
    if (n_clips > 1) { static_cast<mtmd_graph_seedvr2_vae &>(*g).n_clips = n_clips; }
    set_lanes(*g);
    ggml_cgraph * gf = encode ? g->build_encode(width, height, n_frames, first, n_ahead) : g->build_decode(width, height, n_frames, first, n_ahead);
    graph = std::move(g);
    return gf;
}

// The inputs of a graph on one card lie there, not in RAM from where every step read all of them again. The text is the same in all steps and keeps its place
ggml_cgraph * mtmd_gen_image_runner::inputs_on_card(ggml_cgraph * gf) {
    if (lanes || split || card.on_cpu) {
        return gf;
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        for (ggml_tensor * t : ggml_graph_node(gf, i)->src) {
            t = t && t->view_src ? t->view_src : t;
            if (t && (t->flags & GGML_TENSOR_FLAG_INPUT)) {
                ggml_backend_sched_set_tensor_backend(backends.sched.get(), t, backends.backend);
                if (std::strcmp(t->name, "inp_text") == 0) {
                    ggml_set_output(t);
                }
            }
        }
    }
    return gf;
}

ggml_cgraph * mtmd_gen_image_runner::build_network(const std::vector<size_t> & which) {
    auto of_text_and_image = [&](auto g) {
        const auto & layout = *layouts[which[0]];
        g->n_chunks = n_chunks;
        g->n_layers = n_layers;
        g->mid = mid;
        for (size_t i : which) {
            g->n_texts.push_back(layouts[i]->n_prefix);
            g->given = g->given || !layouts[i]->which.empty();
            g->n_given = layouts[i]->n_given;
        }
        set_lanes(*g);
        ggml_cgraph * gf = inputs_on_card(g->build_velocity(layout.n_prefix, layout.n_tokens() - layout.n_prefix, (int) which.size()));
        count_ops(gf);
        graph = std::move(g);
        return gf;
    };
    if (is_flux3()) {
        return of_text_and_image(std::make_unique<mtmd_graph_flux3>(model, weights));
    }
    if (is_flux()) {
        return of_text_and_image(std::make_unique<mtmd_graph_flux>(model, weights));
    }
    if (is_ideogram()) {
        return of_text_and_image(std::make_unique<mtmd_graph_ideogram>(model, weights));
    }
    if (is_z_image()) {
        return of_text_and_image(std::make_unique<mtmd_graph_z_image>(model, weights));
    }
    if (is_moss_image()) {
        auto g = std::make_unique<mtmd_graph_moss_image>(model, weights);
        g->first_pass = (int) which[0];
        return of_text_and_image(std::move(g));
    }
    if (is_krea()) {
        return of_text_and_image(std::make_unique<mtmd_graph_krea>(model, weights));
    }
    if (is_sd()) {
        const auto & layout = *layouts[which[0]];
        auto g = std::make_unique<mtmd_graph_sd>(model, weights);
        set_lanes(*g);
        ggml_cgraph * gf = inputs_on_card(g->build_velocity(layout.n_prefix, layout.cols, (layout.n_tokens() - layout.n_prefix) / layout.cols, (int) which.size()));
        count_ops(gf);
        graph = std::move(g);
        return gf;
    }
    auto g = std::make_unique<mtmd_graph_qwen_image>(model, weights);
    g->n_chunks = n_chunks;
    g->n_layers = n_layers;
    set_lanes(*g);
    g->mid = mid;
    std::vector<mtmd_gen_image_pass> passes;
    for (size_t i : which) {
        passes.push_back({ layouts[i], n_text[i], prefixes.empty() ? nullptr : &prefixes[i] });
    }
    ggml_cgraph * gf = inputs_on_card(g->build_velocity(passes));
    count_ops(gf);
    graph = std::move(g);
    return gf;
}

ggml_cgraph * mtmd_gen_image_runner::build_network_video(int n_tokens, int n_given, int n_passes) {
    auto of_clip = [&](auto g) {
        g->n_chunks = n_chunks;
        g->n_layers = n_layers;
        g->mid = mid;
        set_lanes(*g);
        ggml_cgraph * gf = inputs_on_card(g->build_velocity(n_tokens, n_given, n_passes));
        count_ops(gf);
        graph = std::move(g);
        return gf;
    };
    if (is_ltx()) {
        auto g = std::make_unique<mtmd_graph_ltx>(model, weights);
        g->n_first = h3.rows * h3.cols;
        g->n_sound = sound_rows();
        return of_clip(std::move(g));
    }
    if (is_h3()) {
        auto g = std::make_unique<mtmd_graph_h3>(model, weights);
        g->n_chunks = n_chunks;
        g->n_layers = n_layers;
        g->mid = mid;
        set_lanes(*g);
        ggml_cgraph * gf = inputs_on_card(g->build_velocity(h3.n_text, n_given, 2 * h3.n_sound_steps, n_tokens - n_given - 2 * h3.n_sound_steps, n_passes));
        count_ops(gf);
        graph = std::move(g);
        return gf;
    }
    if (is_ace()) {
        GGML_ASSERT(n_given == 0 && n_passes == 1);
        auto g = std::make_unique<mtmd_graph_ace>(model, weights);
        g->n_layers = n_layers;
        set_lanes(*g);
        ggml_cgraph * gf = inputs_on_card(g->build_velocity(n_tokens, h3.n_text));
        count_ops(gf);
        graph = std::move(g);
        return gf;
    }
    if (is_stable_audio()) {
        GGML_ASSERT(n_given == 0 && n_passes == 1);
        auto g = std::make_unique<mtmd_graph_stable_audio>(model, weights);
        g->n_layers = n_layers;
        set_lanes(*g);
        ggml_cgraph * gf = inputs_on_card(g->build_velocity(n_tokens));
        count_ops(gf);
        graph = std::move(g);
        return gf;
    }
    auto g = std::make_unique<mtmd_graph_wan>(model, weights);
    g->split = split != nullptr;
    g->net   = stage.part == NETWORK_HIGH ? "dit_high" : "dit";
    return of_clip(std::move(g));
}

mtmd_gen_image_runner::running mtmd_gen_image_runner::steps_of(const std::vector<const mtmd_gen_image_layout *> & layouts, const std::vector<int> & n_text) {
    this->layouts = layouts;
    this->n_text  = n_text;
    running next;
    next.part    = NETWORK;
    next.choices = network_choices(/* with_kept */ !text_changes(), /* with_together */ layouts.size() > 1);
    std::vector<size_t> both;
    for (size_t i = 0; i < layouts.size(); i++) {
        next.graphs.push_back([=]() { return build_network({ i }); });
        next.tokens.emplace_back(layouts[i]->n_tokens(), text_changes() ? 0 : layouts[i]->n_prefix);
        both.push_back(i);
    }
    if (layouts.size() > 1) {
        next.together.push_back([=]() { return build_network(both); });
    }
    next.copies = [this](int n) { return build_network(std::vector<size_t>(n, 0)); };
    next.make_kept = [this](ggml_context * ctx) {
        const int n_head = model.hparams.n_head;
        for (const auto * layout : this->layouts) {
            prefixes.emplace_back();
            for (int il = 0; il < model.hparams.n_layer; il++) {
                prefixes.back().k.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, model.hparams.n_embd / n_head, n_head, layout->n_prefix));
                prefixes.back().v.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, model.hparams.n_embd / n_head, n_head, layout->n_prefix));
            }
        }
    };
    return next;
}

void mtmd_gen_image_runner::begin_steps(const std::vector<const mtmd_gen_image_layout *> & layouts, const std::vector<int> & n_text) { text_lies = nullptr; enter(steps_of(layouts, n_text)); }
void mtmd_gen_image_runner::begin_steps_video(int n_tokens, int n_given, bool high, int n_passes) { text_lies = nullptr; enter(steps_of_video(n_tokens, n_given, high, n_passes)); }
void mtmd_gen_image_runner::time_cards(const std::vector<const mtmd_gen_image_layout *> & layouts, const std::vector<int> & n_text) { time_cards(steps_of(layouts, n_text)); }
void mtmd_gen_image_runner::time_cards_video(int n_tokens, int n_given, int n_passes) { time_cards(steps_of_video(n_tokens, n_given, false, n_passes)); } // both networks have the same size

mtmd_gen_image_runner::running mtmd_gen_image_runner::steps_of_video(int n_tokens, int n_given, bool high, int n_passes) {
    running next;
    next.part    = high ? NETWORK_HIGH : NETWORK;
    if (is_magi()) {
        next.choices = network_choices(false, false);
        ggml_backend_dev_t dev = ggml_backend_get_device(backends.backend);
        const auto   large = magi_large();
        const size_t most  = large.size() < 2 || !card.layered() ? 0 : std::min(large.size(), llama_layer_pool_room_fork(dev) / magi_bytes(dev));
        const size_t least = mtmd_cards(backends.backend).all.size() > 1 ? 1 : 2;
        std::vector<choice> with;
        for (size_t n = most; n >= least; n--) {
            choice c = { true, true };
            c.units = (int) n;
            with.push_back(c);
        }
        // both GPUs share a layer: half of the computing and half of the sending each. Layers in turn need all of the computing, so they come next. --moe media-split: 1 only the first, 3 only the second, 4 neither: small pieces
        // That is the order until plan_units() has timed the cards
        const char * o = llama_moe_get_opt("media-split");
        const int hand = o ? atoi(o) : -1;
        if (hand == 4) { with.clear(); }
        if (hand == 3 || hand == 0 || hand == 4) { /* no shared ones */ } else if (least == 1 && large.size() > 1 && card.layered()) {
            std::vector<choice> shared;
            for (size_t n = std::min(large.size(), llama_layer_pool_room_fork(dev) / magi_bytes(dev, 0, 2)); n >= 2; n--) {
                choice c = { true, true };
                c.units  = (int) n;
                c.shared = true;
                shared.push_back(c);
            }
            if (hand == 1) { with.clear(); }
            with.insert(with.begin(), shared.begin(), shared.end());
        }
        next.choices.insert(next.choices.begin(), with.begin(), with.end());
        next.make_kept = [this, large, n_rows = n_tokens + sound_rows() + h3.n_text](ggml_context * ctx) {
            const choice & c = stage.choices[stage.i_choice];
            const size_t n_parts = c.shared ? 2 : 1;
            for (int i = 0; i < c.units; i++) { units_here.push_back(magi_place(ctx, 0, n_parts)); }
            for (size_t part = 0; part < n_parts; part++) { // for the graph that is measured. The heads of the other card stand for as many of this one: a whole layer needs more room than a part
                const auto names = magi_names(large[0], part, n_parts);
                if (names.size() != units_here[0].size()) { throw std::runtime_error("the experts of a layer cannot be shared"); }
                for (size_t i = 0; i < names.size(); i++) { weights[names[i]] = units_here[0][i]; }
            }
            if (c.shared) {
                rows_first = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mtmd_graph_magi::n_streams * model.hparams.n_embd, n_rows / 2);
            }
        };
        for (const auto & [from, to] : magi_parts(large)) {
            if (from == large[0] || std::find(large.begin(), large.end(), from) == large.end()) { next.with_units.push_back([=, from = from, to = to]() { return build_magi(n_tokens, from, to); }); }
        }
        std::vector<int> alone;
        for (const auto & [layer, tensors] : model.rolling) { alone.push_back(layer); }
        for (const auto & [from, to] : magi_parts(alone)) { next.graphs.push_back([=, from = from, to = to]() { return build_magi(n_tokens, from, to); }); }
        next.tokens.emplace_back(n_tokens + sound_rows() + h3.n_text, 0);
        next.copies = [=](int) { return build_magi(n_tokens, 0, 1); };
        return next;
    }
    next.choices = network_choices(/* with_kept */ false, /* with_together */ false); // on one GPU the passes run one after the other: together they take twice the room
    for (int i = 0; i < n_passes; i++) {
        next.graphs.push_back([=]() { return build_network_video(n_tokens, n_given, 1); });
        next.tokens.emplace_back(n_tokens + (is_h3() ? h3.n_text : 0), 0);
    }
    next.copies = [=](int n) { return build_network_video(n_tokens, n_given, n); };
    next.one_pass = is_ace() || is_stable_audio();
    if (n_passes > 1) {
        next.together.push_back([=]() { return build_network_video(n_tokens, n_given, n_passes); }); // several GPUs share all rows: with a pass on each GPU nothing goes between them
    }
    return next;
}

std::vector<ggml_backend_t> mtmd_gen_image_runner::cards_now() const {
    if (!lanes) {
        return { backends.backend };
    }
    std::vector<ggml_backend_t> res;
    for (size_t j : lanes->active()) {
        res.push_back(cards->all[j]);
    }
    return res;
}

ggml_context * mtmd_gen_image_runner::kept_tensors::add(size_t n_tensors) {
    ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * n_tensors, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ctx.emplace_back(ggml_init(params));
    return ctx.back().get();
}

bool mtmd_gen_image_runner::kept_tensors::take(const std::vector<ggml_backend_t> & cards, bool in_ram) {
    no_places.clear();
    for (size_t j = 0; j < ctx.size(); j++) {
        ggml_backend_dev_t dev = ggml_backend_get_device(cards[j]);
        if (in_ram) {
            bufs.emplace_back(ggml_backend_alloc_ctx_tensors_from_buft(ctx[j].get(), ggml_backend_dev_host_buffer_type(dev)));
            if (!bufs.back()) {
                return false;
            }
        } else {
            holds.push_back(std::make_unique<mtmd_pool_hold>());
            if (!holds.back()->take(dev, ctx[j].get())) {
                return false;
            }
        }
    }
    return true;
}

mtmd_gen_image_runner::kept_middle * mtmd_gen_image_runner::middle_of(const void * key, int n_rows, int n_more) {
    for (const auto & [k, m] : middles) {
        if (k == key) {
            return m.get();
        }
    }
    // the graphs go behind it
    unplace();
    if (lanes) {
        lanes->done();
    }
    auto m = std::make_unique<kept_middle>();
    const auto cards = cards_now();
    const auto used  = lanes ? lanes->active() : std::vector<size_t>{ 0 };
    for (size_t j : used) {
        const int rows = lanes ? lanes->borders[j] - (j == 0 ? 0 : lanes->borders[j - 1]) : n_rows;
        ggml_context * ctx = m->tensors.add(2);
        for (auto * list : { &m->of.seen, &m->of.added }) {
            list->push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, model.hparams.n_embd, rows + (j == used[0] ? n_more : 0)));
        }
    }
    if (!m->tensors.take(cards, /* in_ram */ false)) {
        return nullptr;
    }
    middles.emplace_back(key, std::move(m));
    return middles.back().second.get();
}

bool mtmd_gen_image_runner::compute_network(const std::function<ggml_cgraph * ()> & build, const inputs & inp, const void * key, int n_rows, bool again,
        std::vector<float> & out, bool & no_room, const std::string & as, int n_passes) {
    text_now = key;
    const double allowed = mtmd_step_reuse_allowed(n_steps);
    // shortcut: not with the matrices divided over cards; add their parts of the rows when that way is picked
    const bool may = allowed > 0.0 && again && !is_sd() && !is_music() && !no_middles && !all_steps && model.hparams.n_layer > 2 && !split && !card.on_cpu && (lanes || card.pooled());
    kept_middle * m = may ? middle_of(key, n_rows, is_ltx() && sound_rows() > 0 ? (int) mtmd_graph_ltx::sound_rows_wide((int64_t) sound_rows() * n_passes, sound_width(), model.hparams.n_embd) : 0) : nullptr;
    if (!m) {
        no_middles = no_middles || may;
        return compute(build, inp, out, no_room, as);
    }
    const size_t n = m->of.seen.size();
    auto run = [&](bool take, double & change_in, double & change_added) {
        m->of.take = take;
        mid = &m->of;
        std::vector<std::pair<std::string, std::vector<float>>> more;
        for (size_t j = 0; j < n; j++) {
            more.emplace_back("change_in_" + std::to_string(j), std::vector<float>(2));
            if (!take) {
                more.emplace_back("change_added_" + std::to_string(j), std::vector<float>(2));
            }
        }
        const bool ok = compute(build, inp, out, no_room, as + (take ? ", middle taken" : ", middle kept"), &more);
        mid = nullptr;
        double sum[2][2] = {};
        for (const auto & [name, v] : more) {
            const int i = name.rfind("change_added", 0) == 0;
            sum[i][0] += v[0];
            sum[i][1] += v[1];
        }
        change_in    = std::sqrt(sum[0][0] / sum[0][1]);
        change_added = std::sqrt(sum[1][0] / sum[1][1]);
        return ok;
    };
    double change_in = 0.0, change_added = 0.0, error = INFINITY;
    bool taken = false;
    if (m->gauge.expected() < 2.0 * allowed) { // a try costs two layers
        if (!run(true, change_in, change_added)) {
            return false;
        }
        error = m->gauge.error(change_in);
        taken = error < allowed;
    }
    if (!taken) {
        if (!run(false, change_in, change_added)) {
            if (no_room && !m->gauge.known()) { // the first graph beside them: without them there may be room
                LOG_WRN("%s: the card has no room to keep the middle layers' part, every step is computed\n", __func__);
                drop_middles();
                no_middles = true;
                return compute(build, inp, out, no_room, as);
            }
            return false;
        }
        m->gauge.computed(change_in, change_added);
    } else {
        m->gauge.taken();
    }
    LOG_INF("%s: middle layers %s, estimated error %.1f %%\n", __func__, taken ? "taken from an earlier step" : "computed", 100.0 * error);
    return true;
}

bool mtmd_gen_image_runner::run_passes(size_t from, size_t to, const std::vector<float> & latent, const std::vector<const float *> & texts, float time, std::vector<std::vector<float>> & out, bool & no_room) {
    const bool reuse = !prefixes.empty() && prefixes[from].filled;

    const float times[3] = { time * 1000.0f, 0.0f, h3.next * 1000.0f }; // the prefix is always seen as free of noise
    std::vector<int32_t> pos[3], which_picture;
    std::vector<float> latents, rows;
    std::vector<std::pair<std::string, std::vector<ggml_fp16_t>>> masks;
    std::vector<size_t> n_out; // values of each pass
    const ggml_fp16_t hidden = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    int base = 0;
    for (size_t p = from; p < to; p++) {
        const mtmd_gen_image_layout & layout = *layouts[p];
        const int first = reuse ? layout.n_prefix : 0;
        for (int i = 0; i < 3; i++) {
            pos[i].insert(pos[i].end(), layout.pos[i].begin() + first, layout.pos[i].end());
        }
        which_picture.insert(which_picture.end(), layout.which.begin(), layout.which.end());
        n_out.push_back((size_t) (layout.n_tokens() - layout.n_prefix) * n_channels * n_patch * n_patch);
        latents.insert(latents.end(), reuse ? latent.end() - n_out.back() : latent.begin(), latent.end()); // the noisy picture is the last one
        for (const auto & s : layout.segments) {
            if (reuse || s.image >= 0) {
                continue;
            }
            std::vector<ggml_fp16_t> mask((size_t) s.end * (s.end - s.start), ggml_fp32_to_fp16(0.0f));
            for (int q = s.start; q < s.end; q++) {
                std::fill(mask.begin() + (size_t) (q - s.start) * s.end + q + 1, mask.begin() + (size_t) (q - s.start + 1) * s.end, hidden);
            }
            masks.emplace_back("inp_mask_" + std::to_string(base + s.start), std::move(mask));
        }
        if (!reuse) {
            if (to - from > 1) {
                rows.insert(rows.end(), texts[p], texts[p] + (size_t) n_text[p] * model.hparams.projection_dim);
            }
        }
        base += layout.n_tokens() - first;
    }
    inputs inp = { { "inp_latent", bytes_of(latents) }, { "inp_time", { times, (is_sd() ? 1 : is_flux3() ? 3 : 2) * sizeof(float) } } };
    if (!seen.empty()) { inp.push_back({ "inp_seen", bytes_of(seen) }); }
    for (int i = 0; i < (is_sd() ? 0 : is_krea() ? 2 : 3); i++) { // the text of Krea has no places
        inp.push_back({ "inp_pos_" + std::to_string(i), bytes_of(pos[i]) });
    }
    if (!which_picture.empty()) { inp.push_back({ "inp_pos_3", bytes_of(which_picture) }); }
    if (!reuse) {
        inp.push_back({ "inp_text", to - from > 1 ? bytes_of(rows) : std::pair<const void *, size_t>(texts[from], (size_t) n_text[from] * model.hparams.projection_dim * sizeof(float)) });
    }
    for (const auto & [name, mask] : masks) {
        inp.push_back({ name, bytes_of(mask) });
    }

    std::vector<float> all;
    // a pass that fills the kept rows and one that reads them are two graphs
    const std::string as = "passes " + std::to_string(from) + " to " + std::to_string(to) + (reuse ? " kept" : "") + " in " + std::to_string(n_chunks) + ", " + std::to_string(n_layers) + " layers";
    std::vector<size_t> which(to - from);
    std::iota(which.begin(), which.end(), from);
    if (!compute_network([&]() { return build_network(which); }, inp, texts[from], base, reuse || prefixes.empty(), all, no_room, as)) {
        return false;
    }
    size_t at = 0;
    for (size_t p = from; p < to; p++) {
        out[p].assign(all.begin() + at, all.begin() + at + n_out[p - from]);
        at += n_out[p - from];
        if (!prefixes.empty()) {
            prefixes[p].filled = true;
        }
    }
    GGML_ASSERT(at == all.size());
    return true;
}

bool mtmd_gen_image_runner::step(size_t n_passes, const std::function<bool(size_t from, size_t to, bool & no_room)> & run) {
    while (true) {
        bool ok = true, no_room = false;
        auto once = [&](int n) -> double {
            n_layers = n;
            const int64_t t0 = ggml_time_us();
            const size_t  in = lanes || stage.choices[stage.i_choice].together ? n_passes : 1; // passes in one graph
            const size_t  to = all_steps && !searching && claim == 0.0 ? in : n_passes; // the start only brings the weights and the kernels: the other passes are alike
            for (size_t i = 0; ok && i < to; i += in) {
                ok = run(i, i + in, no_room);
            }
            return ok ? (ggml_time_us() - t0) / 1e6 : INFINITY;
        };
        const int all = model.hparams.n_layer;
        if (all_steps && !searching && claim > 0.0) { // is the way as fast as the planner said?
            const auto t = mtmd_time_by_length(all, [&](int n) { const double s = once(n); return std::isinf(s) ? std::vector<double>() : std::vector<double>{ s }; });
            last_step = t.empty() ? INFINITY : t[0];
        } else {
            last_step = !all_steps ? once(0) : searching ? std::min({ once(0), once(0), once(0) }) : once(1);
        }
        n_layers = 0;
        if (ok || !no_room || !enter_smaller()) {
            took.push_back(last_step);
            return ok;
        }
    }
}

bool mtmd_gen_image_runner::velocity(const std::vector<float> & latent, const std::vector<const float *> & texts, float time, std::vector<std::vector<float>> & out) {
    out.resize(layouts.size());
    if (is_sd()) {
        const auto level = mtmd_gen_image_sd_level_of(time);
        std::vector<float> x = latent;
        for (float & v : x) {
            v *= level.scale;
        }
        return step(layouts.size(), [&](size_t from, size_t to, bool & no_room) { // the start runs only the first pass
            if (!run_passes(from, to, x, texts, level.time / 1000.0f, out, no_room)) {
                return false;
            }
            for (size_t p = from; p < to; p++) {
                mtmd_gen_image_sd_velocity(level, model.hparams.gen_image_v_prediction, x, out[p]);
            }
            return true;
        });
    }
    if (is_z_image()) { // its picture has rows of padding, which are zeros
        std::vector<float> x = latent;
        x.resize((size_t) (layouts[0]->n_tokens() - layouts[0]->n_prefix) * n_channels * n_patch * n_patch, 0.0f);
        return step(layouts.size(), [&](size_t from, size_t to, bool & no_room) {
            if (!run_passes(from, to, x, texts, time, out, no_room)) {
                return false;
            }
            for (size_t p = from; p < to; p++) {
                out[p].resize(latent.size());
            }
            return true;
        });
    }
    return step(layouts.size(), [&](size_t from, size_t to, bool & no_room) { return run_passes(from, to, latent, texts, time, out, no_room); });
}

std::vector<std::pair<int, int>> mtmd_gen_image_runner::magi_parts(const std::vector<int> & alone) const {
    const int all = n_layers > 0 ? std::min(n_layers, model.hparams.n_layer) : model.hparams.n_layer;
    std::vector<std::pair<int, int>> res;
    int from = 0;
    for (int layer : alone) {
        if (layer >= all) { break; }
        if (layer > from) { res.emplace_back(from, layer); }
        res.emplace_back(layer, layer + 1);
        from = layer + 1;
    }
    if (from < all) { res.emplace_back(from, all); }
    return res;
}

ggml_cgraph * mtmd_gen_image_runner::build_magi(int n_clip, int from, int to) {
    auto g = std::make_unique<mtmd_graph_magi>(model, weights);
    g->n_layers = n_layers;
    g->from = from;
    g->to   = to;
    set_lanes(*g);
    ggml_cgraph * gf = inputs_on_card(g->build_velocity(n_clip, h3.n_sound_steps, h3.n_text));
    count_ops(gf);
    graph = std::move(g);
    return gf;
}

static const std::string magi_layers = "v.gen.dit.block.layers.";

std::vector<std::string> mtmd_gen_image_runner::magi_names(int layer, size_t part, size_t n_parts) const {
    const std::string prefix = magi_layers + std::to_string(layer) + ".";
    std::vector<std::string> res;
    for (auto it = model.cbx_tensors.lower_bound(prefix); it != model.cbx_tensors.end() && it->first.rfind(prefix, 0) == 0; ++it) { res.push_back(it->first); }
    if (n_parts > 1) {
        const std::string experts = prefix + "mlp.moe_mlp.";
        auto head = [&](const std::string & name) { return name.rfind(experts, 0) == 0 ? std::atoi(name.c_str() + experts.size()) : -1; };
        int n = 0;
        for (const auto & name : res) { n = std::max(n, head(name) + 1); }
        const int first = mtmd_graph_magi::first_head(part, n_parts, n), last = mtmd_graph_magi::first_head(part + 1, n_parts, n);
        res.erase(std::remove_if(res.begin(), res.end(), [&](const std::string & name) { const int h = head(name); return h >= 0 && (h < first || h >= last); }), res.end());
    }
    return res;
}

std::vector<int> mtmd_gen_image_runner::magi_large() const {
    std::vector<int> res;
    size_t most = 0;
    for (int il = 0; il < model.hparams.n_layer; il++) {
        size_t bytes = 0;
        for (const auto & name : magi_names(il)) { bytes += ggml_nbytes(model.cbx_tensors.at(name)); }
        if (bytes > most) {
            most = bytes;
            res.clear();
        }
        if (bytes == most) { res.push_back(il); }
    }
    return res;
}

std::vector<ggml_tensor *> mtmd_gen_image_runner::magi_place(ggml_context * ctx, size_t part, size_t n_parts) const {
    std::vector<ggml_tensor *> res;
    for (const auto & name : magi_names(magi_large()[0], part, n_parts)) {
        res.push_back(ggml_dup_tensor(ctx, model.cbx_tensors.at(name)));
        ggml_set_name(res.back(), name.c_str());
    }
    return res;
}

size_t mtmd_gen_image_runner::magi_bytes(ggml_backend_dev_t dev, size_t part, size_t n_parts) const {
    const auto ctx = magi_context(model.cbx_tensors.size());
    magi_place(ctx.get(), part, n_parts);
    return mtmd_pool_hold::bytes(dev, ctx.get());
}

ggml_cgraph * mtmd_gen_image_runner::build_unit(const magi_unit & u, ggml_backend_sched_t sched, ggml_backend_t on, int n_clip, int layer) {
    mtmd_gen_image_weights here;
    const auto names = magi_names(layer);
    for (size_t i = 0; i < names.size(); i++) { here[names[i]] = u.on[0].second[i]; }
    auto g = std::make_unique<mtmd_graph_magi>(model, here);
    g->n_layers = n_layers;
    g->from = layer;
    g->to   = layer + 1;
    ggml_cgraph * gf = g->build_velocity(n_clip, h3.n_sound_steps, h3.n_text);
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        for (ggml_tensor * t : ggml_graph_node(gf, i)->src) {
            t = t && t->view_src ? t->view_src : t;
            if (t && (t->flags & GGML_TENSOR_FLAG_INPUT)) { ggml_backend_sched_set_tensor_backend(sched, t, on); }
        }
    }
    graph = std::move(g); // the operations live in its context
    return gf;
}

void mtmd_gen_image_runner::send_layer(magi_unit & u, int layer) {
    const auto it = model.rolling.find(layer);
    if (it != model.rolling.end()) { roll_wait(layer); }
    auto send = [&](size_t part) {
        const auto names = magi_names(layer, part, u.on.size());
        const auto & to  = u.on[part].second;
        for (size_t i = 0; i < names.size(); i++) {
            ggml_tensor * t = model.cbx_tensors.at(names[i]);
            GGML_ASSERT(ggml_nbytes(t) == ggml_nbytes(to[i]));
            if (ggml_backend_buffer_is_host(t->buffer)) {
                // the link serves one copy after the other: the small ones of the layer that runs now wait for one piece at most
                static constexpr size_t piece = (size_t) 32 << 20;
                for (size_t at = 0, n = ggml_nbytes(t); at < n; at += piece) { ggml_backend_tensor_set(to[i], (const char *) t->data + at, at, std::min(piece, n - at)); }
            } else { // the stage laid it on the first card, beside the small ones of the other layers
                ggml_backend_tensor_copy(t, to[i]);
            }
        }
    };
    std::vector<std::future<void>> others; // over all links at once
    for (size_t part = 1; part < u.on.size(); part++) { others.push_back(std::async(std::launch::async, send, part)); }
    send(0);
    for (auto & f : others) { f.get(); }
    if (it == model.rolling.end()) { return; }
    std::vector<int> turns; // the place in RAM is free: the next one that needs it
    std::copy_if(units->order.begin(), units->order.end(), std::back_inserter(turns), [&](int il) { return model.rolling.count(il) > 0; });
    if (turns.size() > 1) {
        const auto next = std::next(std::find(turns.begin(), turns.end(), layer));
        roll_begin(next == turns.end() ? turns[0] : *next);
    }
}

void mtmd_gen_image_runner::open_units(int n_clip) {
    unplace();
    auto u = std::make_unique<magi_units>();
    const auto large = magi_large();
    u->cards.emplace_back();
    u->cards[0].backends = &backends;
    for (const auto & tensors : units_here) { u->all.push_back({ { { 0, tensors } } }); }
    std::vector<ggml_backend_dev_t> others;
    {
        const mtmd_cards every(backends.backend);
        for (size_t j = 1; j < every.all.size(); j++) { others.push_back(ggml_backend_get_device(every.all[j])); }
    }
    for (ggml_backend_dev_t dev : others) {
        magi_card next;
        next.own      = std::make_unique<mtmd_backends>(dev, n_threads, model.max_nodes, nullptr, nullptr);
        next.backends = next.own.get();
        const size_t each = magi_bytes(dev);
        size_t work = 0;
        const size_t room = llama_layer_pool_room_fork(dev); // it opens the pool of the card: the places and the graphs are runs of it, nothing asks the driver for memory between two layers
        {
            const auto ctx = magi_context(model.cbx_tensors.size());
            const magi_unit one = { { { u->cards.size(), magi_place(ctx.get()) } } };
            const mtmd_no_place nowhere(ggml_backend_dev_buffer_type(dev), ctx.get());
            ggml_backend_sched_t sched = next.backends->sched.get();
            std::vector<size_t> sizes(ggml_backend_sched_get_n_backends(sched), 0);
            ggml_backend_sched_reserve_size_placed_fork(sched, build_unit(one, sched, next.backends->backend, n_clip, large[0]), sizes.data());
            work = llama_layer_pool_need_fork(sched, dev, sizes[0], 0);
            ggml_backend_sched_reset(sched);
        }
        const size_t n = std::min(room > work ? (room - work) / each : 0, large.size() - std::min(large.size(), u->all.size()));
        LOG_INF("%s: %s has %.1f MiB free, a graph takes %.1f, a layer %.1f: places for %zu layers\n", __func__, ggml_backend_dev_name(dev), room / 1048576.0, work / 1048576.0, each / 1048576.0, n);
        if (n == 0) { continue; }
        next.ctx = magi_context(n * model.cbx_tensors.size());
        std::vector<magi_unit> places;
        for (size_t i = 0; i < n; i++) { places.push_back({ { { u->cards.size(), magi_place(next.ctx.get()) } } }); }
        next.buf.reset(ggml_backend_alloc_ctx_tensors(next.ctx.get(), next.backends->backend));
        if (!next.buf) { continue; }
        ggml_backend_buffer_set_usage(next.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        u->all.insert(u->all.end(), places.begin(), places.end());
        u->cards.push_back(std::move(next));
    }
    // shortcut: with a single place in all nothing lands ahead, on a computer whose second card is too small for a layer
    const size_t second = u->cards.size() > 1 ? units_here.size() : 1;
    // on the cards in turn: then the next one can land on a card that computes nothing
    for (size_t i = 0; i < std::max(second, u->all.size() - second); i++) {
        if (i < second) { u->land.push_back(i); }
        if (second + i < u->all.size()) { u->land.push_back(second + i); }
    }
    units = std::move(u);
    fill_units(large);
}

// the layers that stay take their places
void mtmd_gen_image_runner::fill_units(const std::vector<int> & large) {
    auto & u = units;
    std::vector<int> turns;
    for (const auto & [layer, tensors] : model.rolling) { turns.push_back(layer); }
    mtmd_layer_cost costs;
    for (size_t part = 0; part < u->all[0].on.size(); part++) { // over all links at once
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(u->all[0].on[part].second[0]->buffer));
        costs.send = std::max(costs.send, magi_bytes(dev, part, u->all[0].on.size()) / std::max(1e9, llama_link_gbs_fork(dev) * 1e9));
    }
    costs.read    = read_seconds;
    costs.compute = layer_seconds;
    const size_t n_land = layer_seconds > 0.0 ? mtmd_land_places(large, turns, u->all.size(), costs) : std::min<size_t>(2, u->all.size());
    u->land.resize(n_land); // of all places
    LOG_INF("%s: DECISION media_ahead: %zu of %zu places are for layers on their way (a layer is sent in %.0f ms, read in %.0f, computed in %.0f%s)\n", __func__, n_land, u->all.size(), costs.send * 1e3,
            costs.read * 1e3, costs.compute * 1e3, layer_seconds > 0.0 ? "" : ": not timed");
    const auto fixed = mtmd_layers_fixed(large, turns, u->all.size() >= large.size() ? large.size() : u->all.size() - u->land.size());
    if (fixed.size() == large.size()) { u->land.clear(); }
    std::copy_if(large.begin(), large.end(), std::back_inserter(u->order), [&](int il) { return std::find(fixed.begin(), fixed.end(), il) == fixed.end(); });
    size_t at = 0;
    for (int layer : fixed) {
        while (std::find(units->land.begin(), units->land.end(), at) != units->land.end()) { at++; }
        magi_unit & place = units->all[at++];
        place.layer = layer;
        const auto it = model.rolling.find(layer);
        if (it == model.rolling.end()) {
            send_layer(place, layer);
            continue;
        }
        for (size_t part = 0; part < place.on.size(); part++) {
            const auto names = magi_names(layer, part, place.on.size());
            std::vector<std::pair<ggml_tensor *, size_t>> from_drive;
            for (const auto & [t, offset] : it->second) {
                const auto at = std::find(names.begin(), names.end(), t->name);
                if (at != names.end()) { from_drive.emplace_back(place.on[part].second[at - names.begin()], offset); }
            }
            model.parts->read(from_drive, ggml_backend_buft_get_device(ggml_backend_buffer_get_type(place.on[part].second[0]->buffer)));
        }
    }
    const size_t n_read = std::count_if(units->order.begin(), units->order.end(), [&](int il) { return model.rolling.count(il) > 0; });
    LOG_INF("%s: %zu of %zu large layers stay on %zu cards, the others land in %zu places\n", __func__, fixed.size(), large.size(), units->cards.size(), units->land.size());
    if (n_read > 1) { LOG_WRN("%s: SLOW: %zu layers have no room in RAM or on a card, they are read from the drive in every step\n", __func__, n_read); }
}

ggml_cgraph * mtmd_gen_image_runner::build_shared(const mtmd_lane_cards & on, const magi_unit & u, const std::vector<ggml_tensor *> & here, int n_clip, int layer) {
    std::vector<mtmd_gen_image_weights> own(u.on.size());
    auto g = std::make_unique<mtmd_graph_magi>(model, model.cbx_tensors);
    for (size_t j = 0; j < u.on.size(); j++) {
        const auto names = magi_names(layer, j, u.on.size());
        for (size_t i = 0; i < names.size(); i++) { own[j][names[i]] = u.on[j].second[i]; }
        g->lanes.push_back({ &own[j], on.borders[j] });
    }
    g->place    = [&on](size_t j, ggml_tensor * t) { on.place(j, t); };
    g->here     = here;
    g->n_layers = n_layers;
    g->from     = layer;
    g->to       = layer + 1;
    ggml_cgraph * gf = g->build_velocity(n_clip, h3.n_sound_steps, h3.n_text);
    graph = std::move(g);
    return gf;
}

// The first two cards share each layer. false: the other one has no room for two places
bool mtmd_gen_image_runner::open_shared(int n_clip) {
    unplace();
    auto u = std::make_unique<magi_units>();
    u->shared_cards = std::make_unique<mtmd_cards>(backends.backend);
    if (u->shared_cards->all.size() < 2) { return false; }
    const std::vector<ggml_backend_t> two(u->shared_cards->all.begin(), u->shared_cards->all.begin() + 2);
    ggml_backend_dev_t dev = ggml_backend_get_device(two[1]);
    const auto large = magi_large();
    const int  n = n_clip + h3.n_sound_steps + h3.n_text;
    u->shared = std::make_unique<mtmd_lane_cards>(two, backends.backend_cpu);
    u->shared->borders = { n / 2, n };
    u->cards.resize(2);
    u->cards[0].backends = &backends;
    auto rows_on = [&](ggml_context * ctx) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mtmd_graph_magi::n_streams * model.hparams.n_embd, n - n / 2); };
    size_t work = 0;
    const size_t room = llama_layer_pool_room_fork(dev); // the pool of the card, see open_units
    const size_t each = magi_bytes(dev, 1, 2), n_rows = (size_t) mtmd_graph_magi::n_streams * model.hparams.n_embd * (n - n / 2) * sizeof(float);
    {
        const auto ctx = magi_context(model.cbx_tensors.size());
        const magi_unit one = { { { 0, units_here[0] }, { 1, magi_place(ctx.get(), 1, 2) } } };
        const std::vector<ggml_tensor *> here = { rows_first, rows_on(ctx.get()) };
        const mtmd_no_place nowhere(ggml_backend_dev_buffer_type(dev), ctx.get());
        ggml_backend_sched_t sched = u->shared->get_sched();
        std::vector<size_t> sizes(ggml_backend_sched_get_n_backends(sched), 0);
        ggml_backend_sched_reset(sched);
        ggml_backend_sched_reserve_size_placed_fork(sched, build_shared(*u->shared, one, here, n_clip, large[0]), sizes.data());
        work = llama_layer_pool_need_fork(sched, dev, sizes[1], 0) + n_rows;
        ggml_backend_sched_reset(sched);
    }
    const size_t places = std::min({ units_here.size(), room > work ? (room - work) / each : 0, large.size() });
    LOG_INF("%s: %s has %.1f MiB free, a graph takes %.1f, its part of a layer %.1f: %zu places on both cards\n", __func__, ggml_backend_dev_name(dev), room / 1048576.0, work / 1048576.0, each / 1048576.0, places);
    if (places < 2) { return false; }
    magi_card & second = u->cards[1];
    second.ctx = magi_context(places * model.cbx_tensors.size() + 1);
    for (size_t i = 0; i < places; i++) { u->all.push_back({ { { 0, units_here[i] }, { 1, magi_place(second.ctx.get(), 1, 2) } } }); }
    u->rows_here = { rows_first, rows_on(second.ctx.get()) };
    second.buf.reset(ggml_backend_alloc_ctx_tensors(second.ctx.get(), two[1]));
    if (!second.buf) { return false; }
    ggml_backend_buffer_set_usage(second.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (size_t i = 0; i < places; i++) { u->land.push_back(i); }
    units = std::move(u);
    fill_units(large);
    return true;
}

bool mtmd_gen_image_runner::compute_shared(magi_unit & u, int n_clip, int layer, const inputs & inp) {
    unplace();
    ggml_cgraph * gf = units->shared->alloc([&]() { return build_shared(*units->shared, u, units->rows_here, n_clip, layer); }, "");
    if (!gf) { return false; }
    for (const auto & [name, data] : inp) {
        ggml_tensor * t = ggml_graph_get_tensor(gf, name.c_str());
        GGML_ASSERT(t != nullptr && ggml_nbytes(t) == data.second);
        ggml_backend_tensor_set(t, data.first, 0, data.second);
    }
    return !units->shared->time(gf).empty();
}

mtmd_gen_image_runner::magi_unit & mtmd_gen_image_runner::unit_with(int layer) {
    auto & u = *units;
    // the layers that belong in the landing places now: this one if it lands, and those that follow it. After the last one come the first ones of the next step
    std::vector<int> wanted;
    const size_t n = u.order.size(), first = std::lower_bound(u.order.begin(), u.order.end(), layer) - u.order.begin();
    for (size_t i = 0; i < std::min(n, u.land.size()); i++) { wanted.push_back(u.order[(first + i) % n]); }
    auto is_wanted = [&](int il) { return std::find(wanted.begin(), wanted.end(), il) != wanted.end(); };
    for (int il : wanted) {
        if (std::any_of(u.land.begin(), u.land.end(), [&](size_t i) { return u.all[i].layer == il; })) { continue; }
        // a layer that is not wanted has computed: the cards were waited for
        magi_unit & to = u.all[*std::find_if(u.land.begin(), u.land.end(), [&](size_t i) { return !is_wanted(u.all[i].layer); })];
        to.layer = il;
        to.ready = u.load = std::async(std::launch::async, [this, &to, il, before = u.load] {
            if (before.valid()) { before.wait(); }
            send_layer(to, il);
        }).share();
    }
    magi_unit & res = *std::find_if(u.all.begin(), u.all.end(), [&](const magi_unit & x) { return x.layer == layer; });
    if (res.ready.valid()) {
        try {
            res.ready.get();
        } catch (...) {
            res.layer = -1;
            throw;
        }
        res.ready = {};
    }
    return res;
}

static bool magi_verifies() {
    const char * o = llama_moe_get_opt("verify");
    return o && atoi(o) != 0;
}

// --moe verify=1: what a layer gives, as numbers to compare with those of another run or strategy: the first line that differs names the layer
static void magi_tell(int layer, const float * rows, size_t n) {
    uint64_t sum = 14695981039346656037ull;
    double   all = 0.0;
    for (size_t i = 0; i < n; i++) {
        uint32_t bits;
        std::memcpy(&bits, rows + i, sizeof(bits));
        sum = (sum ^ bits) * 1099511628211ull;
        all += (double) rows[i] * rows[i];
    }
    LOG_INF("%s: behind layer %d: %zu values, sum %016llx, middle size %.9g\n", __func__, layer, n, (unsigned long long) sum, std::sqrt(all / n));
}

void mtmd_gen_image_runner::verify_layer(const magi_unit & u, int layer) const {
    if (!magi_verifies() || model.rolling.count(layer)) { return; } // shortcut: the place in RAM of a layer that takes turns may hold the next one already
    size_t n = 0, wrong = 0;
    for (size_t part = 0; part < u.on.size(); part++) {
        const auto names = magi_names(layer, part, u.on.size());
        for (size_t i = 0; i < names.size(); i++) {
            const ggml_tensor * t = model.cbx_tensors.at(names[i]);
            std::vector<uint8_t> here(ggml_nbytes(t)), right(ggml_nbytes(t));
            ggml_backend_tensor_get(u.on[part].second[i], here.data(), 0, here.size());
            ggml_backend_tensor_get(t, right.data(), 0, right.size());
            n++;
            if (here != right) {
                wrong++;
                LOG_ERR("%s: WRONG: %s on card %zu is not what lies in RAM\n", __func__, names[i].c_str(), u.on[part].first);
            }
        }
    }
    LOG_INF("%s: layer %d: %zu matrices compared, %zu wrong\n", __func__, layer, n, wrong);
}

bool mtmd_gen_image_runner::compute_unit(magi_unit & u, int n_clip, int layer, const inputs & inp) {
    mtmd_backends & on = *units->cards[u.on[0].first].backends;
    ggml_backend_sched_t sched = on.sched.get();
    if (u.on[0].first == 0) { unplace(); }
    mtmd_pool_lease lease;
    ggml_backend_sched_reset(sched);
    ggml_cgraph * gf = on.alloc_graph([&]() { return build_unit(u, sched, on.backend, n_clip, layer); }, lease);
    if (!gf || (u.on[0].first == 0 && !lease.dev)) {
        ggml_backend_sched_reset(sched);
        return false;
    }
    for (const auto & [name, data] : inp) {
        ggml_tensor * t = ggml_graph_get_tensor(gf, name.c_str());
        GGML_ASSERT(t != nullptr && ggml_nbytes(t) == data.second);
        ggml_backend_tensor_set(t, data.first, 0, data.second);
    }
    const bool ok = mtmd_compute(sched, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_tensor * t = ggml_graph_get_tensor(gf, "out");
        GGML_ASSERT(ggml_nbytes(t) == ggml_backend_buffer_get_size(units->rows.get()) || ggml_nbytes(t) < ggml_backend_buffer_get_size(units->rows.get()));
        ggml_backend_tensor_get(t, ggml_backend_buffer_get_base(units->rows.get()), 0, ggml_nbytes(t));
    }
    ggml_backend_sched_reset(sched);
    return ok;
}

void mtmd_gen_image_runner::roll_begin(int layer) {
    if (rolled == layer) { return; }
    if (rolling.valid()) { rolling.get(); }
    rolled  = layer;
    rolling = std::async(std::launch::async, [this, layer, dev = ggml_backend_get_device(backends.backend)] {
        const int64_t t0 = ggml_time_us();
        model.parts->read(model.rolling.at(layer), dev);
        read_seconds = (ggml_time_us() - t0) / 1e6;
    });
}

void mtmd_gen_image_runner::roll_wait(int layer) {
    roll_begin(layer);
    if (!rolling.valid()) { return; }
    const int64_t t0 = ggml_time_ms();
    try {
        rolling.get();
    } catch (...) {
        rolled = -1;
        throw;
    }
    LOG_INF("%s: layer %d came from the drive, the card waited %d ms\n", __func__, layer, (int) (ggml_time_ms() - t0));
}

bool mtmd_gen_image_runner::velocity_magi(const std::vector<float> & x, const std::vector<std::pair<const float *, int>> & texts, float time, std::vector<std::vector<float>> & out) {
    static constexpr float from = mtmd_graph_magi::shift_clip, to = mtmd_graph_magi::shift_sound;
    const size_t n_sound = (size_t) sound_rows() * sound_row();
    const int    n_clip  = (int) ((x.size() - n_sound) / n_channels);
    const float  level[2] = { mtmd_graph_magi::level_shifted(time, from, to), mtmd_graph_magi::level_shifted(h3.next, from, to) }; // of the sound, at the start and the end of the step
    const auto   waves   = mtmd_graph_magi::waves({ time, level[0], 0.0f });
    const auto   places  = mtmd_graph_magi::places(h3.n_latent, h3.rows, h3.cols, sound_rows(), h3.n_text);
    out.resize(texts.size());
    GGML_ASSERT(texts.size() == 1 && texts[0].second == h3.n_text);
    return step(1, [&](size_t, size_t, bool & no_room) {
        const bool with_units = !units_here.empty();
        if (with_units && !units) {
            if (!stage.choices[stage.i_choice].shared) {
                open_units(n_clip);
            } else if (!open_shared(n_clip)) {
                auto & all = stage.choices;
                all.erase(std::remove_if(all.begin(), all.end(), [](const choice & c) { return c.shared; }), all.end());
                stage.i_choice = 0;
                no_room = true;
                return false;
            }
        }
        std::vector<int> alone = with_units ? magi_large() : std::vector<int>();
        for (auto it = model.rolling.begin(); !with_units && it != model.rolling.end(); ++it) { alone.push_back(it->first); }
        const bool tells = magi_verifies();
        if (tells && !with_units) { alone = magi_large(); } // each in a graph of its own, as with units
        const auto parts = magi_parts(alone);
        const size_t n_rows = (size_t) mtmd_graph_magi::n_streams * model.hparams.n_embd * (n_clip + h3.n_sound_steps + h3.n_text) * sizeof(float);
        if (with_units && (!units->rows || ggml_backend_buffer_get_size(units->rows.get()) < n_rows)) {
            units->rows.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends.backend)), n_rows));
            if (!units->rows) { throw std::runtime_error("no memory for the rows of the network"); }
        }
        bool in_buffer = false, on_cards = false; // where the rows are
        auto to_cards = [&](const float * from) {
            for (ggml_tensor * t : units->rows_here) {
                ggml_backend_tensor_set(t, from, 0, ggml_nbytes(t));
                from += ggml_nelements(t);
            }
        };
        auto from_cards = [&]() {
            units->shared->done(); // the next graph of the first card alone takes its room
            char * to = (char *) ggml_backend_buffer_get_base(units->rows.get());
            for (ggml_tensor * t : units->rows_here) {
                ggml_backend_tensor_get(t, to, 0, ggml_nbytes(t));
                to += ggml_nbytes(t);
            }
            on_cards  = false;
            in_buffer = true;
        };
        for (size_t i = 0; i < parts.size(); i++) {
            const auto [first, last] = parts[i];
            inputs inp = { { "inp_cos", bytes_of(places.cos) }, { "inp_sin", bytes_of(places.sin) } };
            const bool large = with_units && i > 0 && i + 1 < parts.size() && std::find(alone.begin(), alone.end(), first) != alone.end();
            if (large && units->shared) {
                magi_unit & u = unit_with(first);
                if (!on_cards) { to_cards(in_buffer ? (const float *) ggml_backend_buffer_get_base(units->rows.get()) : magi_rows.data()); }
                on_cards = true;
                verify_layer(u, first);
                if (!compute_shared(u, n_clip, first, inp)) {
                    LOG_WRN("%s: SLOW: the cards have no room for the graph of a layer that they share\n", __func__);
                    auto & all = stage.choices;
                    all.erase(std::remove_if(all.begin(), all.end(), [](const choice & c) { return c.shared; }), all.end());
                    stage.i_choice = 0;
                    no_room = true;
                    return false;
                }
                if (tells) {
                    std::vector<float> all(n_rows / sizeof(float));
                    float * to = all.data();
                    for (ggml_tensor * t : units->rows_here) {
                        ggml_backend_tensor_get(t, to, 0, ggml_nbytes(t));
                        to += ggml_nelements(t);
                    }
                    magi_tell(first, all.data(), all.size());
                }
                continue;
            }
            if (on_cards) { from_cards(); }
            if (first == 0) {
                inp.push_back({ "inp_latent", { x.data() + n_sound, (x.size() - n_sound) * sizeof(float) } });
                inp.push_back({ "inp_sound",  { x.data(), n_sound * sizeof(float) } });
                inp.push_back({ "inp_text",   { texts[0].first, (size_t) text_width() * h3.n_text * sizeof(float) } });
                inp.push_back({ "inp_time",   bytes_of(waves) });
            } else {
                inp.push_back({ "inp_rows", in_buffer ? std::make_pair((const void *) ggml_backend_buffer_get_base(units->rows.get()), n_rows) : bytes_of(magi_rows) });
            }
            if (large) {
                magi_unit & u = unit_with(first);
                verify_layer(u, first);
                if (!compute_unit(u, n_clip, first, inp)) {
                    LOG_WRN("%s: SLOW: a card has no room for the graph beside its layers, they are sent in small pieces\n", __func__);
                    auto & all = stage.choices;
                    all.erase(std::remove_if(all.begin(), all.end(), [](const choice & c) { return c.units > 0; }), all.end());
                    stage.i_choice = 0;
                    no_room = true;
                    return false;
                }
                in_buffer = true;
                if (tells) { magi_tell(first, (const float *) ggml_backend_buffer_get_base(units->rows.get()), n_rows / sizeof(float)); }
                continue;
            }
            // with units the rows stay in pinned RAM: a card copies from there several times faster
            float * rows_at = with_units && i + 1 < parts.size() ? (float *) ggml_backend_buffer_get_base(units->rows.get()) : nullptr;
            const bool turn = !with_units && model.rolling.count(first) > 0;
            if (turn) { roll_wait(first); }
            std::vector<float> & to_rows = i + 1 < parts.size() ? magi_rows : out[0];
            if (!compute([&, first = first, last = last]() { return build_magi(n_clip, first, last); }, inp, to_rows, no_room,
                    std::to_string(n_clip) + " cells, layers " + std::to_string(first) + " to " + std::to_string(last) + " of " + std::to_string(n_layers), nullptr, rows_at)) {
                return false;
            }
            in_buffer = rows_at != nullptr;
            if (tells) { magi_tell(last - 1, rows_at ? rows_at : to_rows.data(), rows_at ? n_rows / sizeof(float) : to_rows.size()); }
            if (turn && model.rolling.size() > 1) { // in the last one: the first one for the next step
                const auto next = std::next(model.rolling.find(first));
                roll_begin(next == model.rolling.end() ? model.rolling.begin()->first : next->first);
            }
        }
        const float faster = time > h3.next ? (level[0] - level[1]) / (time - h3.next) : 1.0f; // the sound has noise levels of its own: its way in this step, for the sampler that knows those of the clip
        for (size_t i = 0; i < n_sound; i++) { out[0][i] *= faster; }
        return true;
    });
}

bool mtmd_gen_image_runner::velocity_video(const std::vector<float> & latent, int n_given, const std::vector<int32_t> pos[3], const std::vector<std::pair<const float *, int>> & texts, float time,
        std::vector<std::vector<float>> & out) {
    if (is_magi()) { return velocity_magi(latent, texts, time, out); }
    const int    n_tokens = (int) pos[0].size();
    const size_t n_text   = (size_t) text_width() * (is_h3() || is_music() ? h3.n_text : text_most()); // values
    const size_t n_sound  = is_h3() ? (size_t) 2 * h3.n_sound_steps * n_channels * n_patch * n_patch : 0;
    const auto   freqs    = is_ltx() ? mtmd_gen_image_ltx_freqs(3, model.hparams.n_embd) : std::vector<float>();
    const size_t n_beside = is_ltx() ? (size_t) sound_rows() * mtmd_gen_image_ltx_sound_values : 0; // values of the sound before those of the clip
    const auto   freqs_time   = n_beside > 0 ? mtmd_gen_image_ltx_time_freqs(sound_width()) : std::vector<float>();
    const auto   sound_places = n_beside > 0 ? mtmd_gen_image_ltx_sound_places(sound_rows()) : std::vector<float>();
    const float  times[2] = { time * 1000.0f, 0.0f };
    float there[2][4]; // MiniMax H3, at the start and the end of the step: of the clip, the sound, given frames and a given sound
    for (int i = 0; i < 2 && is_h3(); i++) {
        const float s = std::max(i == 0 ? time : h3.next, 1e-6f);
        there[i][0] = 1.0f - s;
        there[i][1] = 1.0f - mtmd_gen_image_h3_sound_level(s);
        there[i][2] = std::max(1.0f - std::max(time, 1e-6f), 0.999f);
        there[i][3] = 1.0f;
    }
    out.resize(texts.size());
    return step(texts.size(), [&](size_t from, size_t to, bool & no_room) {
        std::vector<float> latents, rows(n_text * (to - from), 0.0f), all, sounds_in, sound_text;
        std::vector<int32_t> at[3];
        for (size_t p = from; p < to; p++) {
            latents.insert(latents.end(), latent.begin() + n_beside, latent.end());
            if (n_beside > 0) {
                sounds_in.insert(sounds_in.end(), latent.begin(), latent.begin() + n_beside);
                const float * t = texts[p].first + n_text;
                sound_text.insert(sound_text.end(), t, t + (size_t) sound_width() * text_most());
            }
            std::copy_n(texts[p].first, (size_t) text_width() * texts[p].second, rows.begin() + (p - from) * n_text);
            for (int i = 0; i < 3; i++) {
                at[i].insert(at[i].end(), pos[i].begin(), pos[i].end());
            }
        }
        inputs inp = {
            { "inp_latent", bytes_of(latents) },
            { "inp_text",   bytes_of(rows) },
            { "inp_time",   { is_h3() ? there[0] : times, sizeof(float) * (is_h3() ? 4 : n_given > 0 ? 2 : 1) } },
        };
        std::vector<int32_t> fine;
        const auto places = is_ltx() ? mtmd_gen_image_ltx_places(at) : is_h3() ? mtmd_gen_image_h3_places(h3.n_text, false, h3.n_sound_steps, h3.n_latent, h3.rows, h3.cols) : std::vector<float>();
        if (is_ltx()) {
            inp.push_back({ "inp_freq", bytes_of(freqs) });
            inp.push_back({ "inp_pos",  bytes_of(places) });
        }
        if (n_beside > 0) {
            inp.push_back({ "inp_sound",      bytes_of(sounds_in) });
            inp.push_back({ "inp_sound_text", bytes_of(sound_text) });
            inp.push_back({ "inp_sound_pos",  bytes_of(sound_places) });
            inp.push_back({ "inp_time_freq",  bytes_of(freqs_time) });
        }
        if (is_ace()) {
            if (near_rows.size() != (size_t) n_tokens * n_tokens) { near_rows = mtmd_graph_ace::near_rows(n_tokens); }
            inp.push_back({ "inp_mask", bytes_of(near_rows) });
        }
        std::vector<float> level, length;
        if (is_stable_audio()) {
            level  = mtmd_graph_stable_audio::waves(time);
            length = mtmd_graph_stable_audio::waves(mtmd_graph_stable_audio::seconds_of(h3.n_frames) / (float) mtmd_graph_stable_audio::n_seconds_most);
            inp[2] = { "inp_time", bytes_of(level) };
            inp.push_back({ "inp_seconds", bytes_of(length) });
            at[0].resize(n_tokens + model.cbx_tensors.at("v.gen.dit.memory_tokens")->ne[1]);
            std::iota(at[0].begin(), at[0].end(), 0);
        }
        for (int i = 0; i < (is_music() ? 1 : 3) && !is_ltx() && !is_h3(); i++) {
            inp.push_back({ "inp_pos_" + std::to_string(i), bytes_of(at[i]) });
        }
        if (is_h3()) {
            mtmd_gen_image_h3_sound_in(latents, n_sound, time);
            if (model.cbx_tensors.count("v.gen.dit.endpoint_time_embedder.proj_in.weight")) { inp.push_back({ "inp_time_next", { there[1], sizeof(there[1]) } }); }
            fine.assign(places.size() / 3 * 4, 0);
            std::transform(places.begin(), places.end(), fine.begin(), [](float x) { return (int32_t) std::lround(x * mtmd_gen_image_h3_fine); });
            inp.push_back({ "inp_pos",       bytes_of(fine) });
        }
        std::vector<float> curve, heads;
        if (is_h3_image()) {
            curve = mtmd_gen_image_h3_curve({ there[0], there[0] + 4 }, (int) model.cbx_tensors.at("v.gen.dit.adaln_t_table")->ne[1]);
            heads = mtmd_gen_image_h3_heads(time, h3.next);
            inp[2] = { "inp_curve", bytes_of(curve) };
            inp.push_back({ "inp_heads", bytes_of(heads) });
        }
        const int n = (int) (to - from);
        const std::string as = std::to_string(n) + " passes of a clip of " + std::to_string(n_tokens) + ", " + std::to_string(n_given) + " given, " + std::to_string(n_beside) + " of sound, in " + std::to_string(n_chunks) + ", " +
            std::to_string(n_layers) + " layers";
        if (!compute_network([&]() { return build_network_video(n_tokens, n_given, n); }, inp, texts[from].first, n * (n_tokens + (is_h3() ? h3.n_text : 0)), true, all, no_room, as, n)) { // MiniMax H3 has its text among the rows
            return false;
        }
        for (size_t p = from; p < to; p++) {
            // the sound of all passes, then their clips
            const auto   sound = all.begin() + (p - from) * n_beside, clips = all.begin() + n * n_beside;
            const size_t n_clip = all.size() / n - n_beside;
            out[p].assign(sound, sound + n_beside);
            out[p].insert(out[p].end(), clips + (p - from) * n_clip, clips + (p - from + 1) * n_clip);
        }
        if (is_h3()) {
            mtmd_gen_image_h3_sound_out(out[from], latents, n_sound, time);
        }
        return true;
    });
}

template void mtmd_gen_image_runner::set_lanes(mtmd_graph_trellis & g) const; // models/trellis.cpp builds these
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_idol & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_flito & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_moge & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_grog3d & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_skintokens & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_gemx & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_hymotion & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_unirig & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_aam & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_clip & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_kandinsky3d & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_kandinsky3d_colours & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_hunyuan3d_colours & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_vecshape & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_direct3d & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_birefnet & g) const;
template void mtmd_gen_image_runner::set_lanes(mtmd_graph_birefnet_1 & g) const;
