#include "mtmd-gen-image.h"
#include "mtmd-split-card.h"
#include "llama-fork.h"

#include "ggml-backend.h"
#include "mtmd-impl.h"
#include "llama.h"

LLAMA_API size_t llama_layer_pool_room_fork(ggml_backend_dev_t dev); // src/llama-moecache-fork.cpp (no header edit)

#include <algorithm>
#include <cmath>
#include <future>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>

double llama_link_gbs_fork(ggml_backend_dev_t dev); // src/llama-gpu-probe-fork.cpp

float mtmd_gen_image_shift(int n_tokens) {
    // on a line through these two points
    const float base_shift = 0.5f, max_shift = 0.9f;
    const float base_tokens = 256.0f, max_tokens = 8192.0f;
    const float slope = (max_shift - base_shift) / (max_tokens - base_tokens);
    return std::exp((float) n_tokens * slope + base_shift - slope * base_tokens);
}

std::vector<float> mtmd_gen_image_sigmas(int n_steps, int n_tokens, float shift) {
    const float terminal = 0.02f; // noise level of the last step
    if (shift <= 0.0f) {
        shift = mtmd_gen_image_shift(n_tokens);
    }

    std::vector<float> sigmas(n_steps + 1, 0.0f);
    for (int i = 0; i < n_steps; i++) {
        const float t = 1.0f - (float) i / (float) n_steps;
        sigmas[i] = shift / (shift + (1.0f / t - 1.0f));
    }
    if (n_steps > 1) {
        const float stretch = (1.0f - sigmas[n_steps - 1]) / (1.0f - terminal);
        for (int i = 0; i < n_steps; i++) {
            sigmas[i] = 1.0f - (1.0f - sigmas[i]) / stretch;
        }
    }
    return sigmas;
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

bool mtmd_gen_image_to_rgba(const std::vector<float> & pixels, int width, int height, int n_frames, int p, int n_colors, uint8_t * rgba) {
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
                out[x * 4 + 3] = 255;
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

const std::vector<mtmd_gen_image_part> & mtmd_gen_image_parts() {
    static const std::vector<mtmd_gen_image_part> parts = {
        { "VAE encoder", 1, { "v.gen.vae.encoder.", "v.gen.vae.quant_conv.",      "v.gen.vae.latent_" } },
        { "network",     2, { "v.gen.dit." } },
        { "VAE decoder", 1, { "v.gen.vae.decoder.", "v.gen.vae.post_quant_conv.", "v.gen.vae.latent_" } },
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
    }
    const mtmd_graph_wan_vae vae(model.cbx_tensors, nullptr);
    n_channels  = vae.n_channels();
    n_colors    = vae.n_colors();
    n_vae_patch = vae.n_patch();
    n_downscale = vae.n_downscale();
    n_patch     = 1;
    if (is_video()) {
        n_patch = (int) std::lround(std::sqrt(model.cbx_tensors.at("v.gen.dit.patch_embedding.weight")->ne[0] / (double) n_channels));
    }
}

bool mtmd_gen_image_runner::compute(const std::function<ggml_cgraph * ()> & build, const inputs & inp, std::vector<float> & out, bool & no_room,
        const std::string & as, std::vector<std::pair<std::string, std::vector<float>>> * more) {
    no_room = false;
    auto read_more = [&](ggml_cgraph * gf) {
        for (size_t i = 0; more && i < more->size(); i++) {
            auto & [name, v] = (*more)[i];
            ggml_tensor * t = ggml_graph_get_tensor(gf, name.c_str());
            GGML_ASSERT(t != nullptr && ggml_nbytes(t) == v.size() * sizeof(float));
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
        const auto status = ggml_backend_sched_graph_compute(lanes->get_sched(), gf);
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
    if (keep && as == placed_as) {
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
        GGML_ASSERT(t != nullptr && ggml_nbytes(t) == data.second);
        ggml_backend_tensor_set(t, data.first, 0, data.second);
    }
    mtmd_backend_cpu_set_n_threads(backends.backend_cpu, n_threads);
    const auto status = ggml_backend_sched_graph_compute(sched, gf);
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
    out.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    read_more(gf);
    if (keep) {
        placed_as = as;
        placed_gf = gf;
        end.r     = nullptr;
    }
    return true;
}

double mtmd_step_reuse_allowed() {
    const char * o = llama_moe_get_opt("stepreuse");
    return o ? std::max(0.0, atof(o) / 100.0) : 0.0;
}

template <typename T>
static std::pair<const void *, size_t> bytes_of(const std::vector<T> & v) {
    return { v.data(), v.size() * sizeof(T) };
}

bool mtmd_gen_image_runner::run_vae(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<float> & inp, std::vector<float> & out) {
    bool no_room = false;
    bool ok = run_groups(encode, width, height, groups, inp, out, /* cpu */ false, no_room);
    if (!no_room) {
        return ok;
    }

    // cells of the latent and of the pixels; a pixel cell holds n_vae_patch x n_vae_patch pixels
    const int lw = width / n_downscale, lh = height / n_downscale, k = n_downscale / n_vae_patch;
    const int n_pixel = n_colors * n_vae_patch * n_vae_patch;
    int n_latent_frames = 0, n_pixel_frames = 0;
    for (size_t i = 0; i < groups.size(); i++) {
        n_latent_frames += encode ? (i == 0 ? 1 : groups[i] / 4) : groups[i];
        n_pixel_frames  += encode ? groups[i] : (i == 0 ? 1 : 4 * groups[i]);
    }
    // f(index in the whole, index in the tile, column and row in the tile): pixels lie plane by plane in a frame, latents cell by cell
    auto each = [&](bool pixels, int tw, int th, int x0, int y0, auto && f) {
        const size_t s = pixels ? k : 1, n_c = pixels ? n_pixel : n_channels, n_f = pixels ? n_pixel_frames : n_latent_frames;
        const size_t w = lw * s, n = w * lh * s, w1 = tw * s, h1 = th * s, n1 = w1 * h1;
        for (size_t t = 0; t < n_f; t++) {
            for (size_t y = 0; y < h1; y++) {
                for (size_t x = 0; x < w1; x++) {
                    const size_t big = (y0 * s + y) * w + x0 * s + x, small = y * w1 + x;
                    for (size_t c = 0; c < n_c; c++) {
                        f(pixels ? (t * n_c + c) * n + big : (t * n + big) * n_c + c, pixels ? (t * n_c + c) * n1 + small : (t * n1 + small) * n_c + c, (int) x, (int) y);
                    }
                }
            }
        }
    };
    const size_t n_cell_in  = encode ? (size_t) k * k * n_pixel * n_pixel_frames : (size_t) n_channels * n_latent_frames; // values of all frames per latent cell
    const size_t n_cell_out = encode ? (size_t) n_channels * n_latent_frames : (size_t) k * k * n_pixel * n_pixel_frames;
    const int so = encode ? 1 : k;
    for (const auto & [tw, th] : mtmd_gen_image_tile_ways(lw, lh)) {
        if (!no_room) {
            break;
        }
        const int ox = tw / 4, oy = th / 4;
        std::vector<float> part_in(n_cell_in * tw * th), part_out, sum, share;
        ok      = true;
        no_room = false;
        for (int y0 : mtmd_gen_image_tiles(lh, th, oy)) {
            for (int x0 : mtmd_gen_image_tiles(lw, tw, ox)) {
                if (!ok) {
                    break;
                }
                each(encode, tw, th, x0, y0, [&](size_t big, size_t small, int, int) { part_in[small] = inp[big]; });
                ok = run_groups(encode, tw * n_downscale, th * n_downscale, groups, part_in, part_out, /* cpu */ false, no_room);
                if (ok) {
                    sum.resize(n_cell_out * lw * lh, 0.0f);
                    share.resize(sum.size(), 0.0f);
                    each(!encode, tw, th, x0, y0, [&](size_t big, size_t small, int x, int y) {
                        const float s = mtmd_gen_image_tile_share(lw * so, tw * so, ox * so, x0 * so, x) * mtmd_gen_image_tile_share(lh * so, th * so, oy * so, y0 * so, y);
                        sum[big]   += s * part_out[small];
                        share[big] += s;
                    });
                }
            }
        }
        if (ok) {
            for (size_t i = 0; i < sum.size(); i++) {
                sum[i] /= share[i];
            }
            out = std::move(sum);
            LOG_WRN("%s: SLOW: the card has no room for the %s in one piece, it ran in tiles of %d x %d pixels\n", __func__,
                    mtmd_gen_image_parts()[encode ? ENCODER : DECODER].name, tw * n_downscale, th * n_downscale);
        }
    }
    return no_room ? run_groups(encode, width, height, groups, inp, out, /* cpu */ true, no_room) : ok;
}

bool mtmd_gen_image_runner::run_groups(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<float> & inp, std::vector<float> & out, bool cpu, bool & no_room) {
    int n_frames = 0;
    for (int n : groups) {
        n_frames += n;
    }
    const size_t n_frame = inp.size() / n_frames; // values of an input frame

    running next;
    next.part = encode ? ENCODER : DECODER;
    next.graphs.push_back([=]() { return build_vae(encode, width, height, groups[0], true); });
    if (groups.size() > 1) {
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
        next.graphs.push_back([=]() { return build_vae(encode, width, height, groups.back(), false); });
        next.make_kept = [=](ggml_context * ctx) {
            // a graph that is not run creates the history
            history.ctx = ctx;
            build_vae(encode, width, height, groups.back(), false);
            history.ctx = nullptr;
        };
    } else {
        next.choices = { { true, false }, { false, false } };
        if (cpu) {
            next.choices = { { false, false, 1, true } };
        }
    }

    for (bool there = enter(std::move(next)); there; there = enter_smaller()) {
        out.clear();
        for (const auto & [name, t] : history.frames) {
            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }
        size_t i_frame = 0;
        bool ok = true;
        for (size_t i = 0; ok && i < groups.size(); i++) {
            std::vector<float> part;
            ok = compute([&]() { return build_vae(encode, width, height, groups[i], i == 0); },
                { { encode ? "inp_pixels" : "inp_latent", { inp.data() + i_frame * n_frame, groups[i] * n_frame * sizeof(float) } } }, part, no_room);
            if (i == 1) {
                out.reserve(out.size() + (groups.size() - 1) * part.size()); // all later groups are of this size
            }
            out.insert(out.end(), part.begin(), part.end());
            i_frame += groups[i];
            history.turn = history.turn < 0 ? -1 : 1 - history.turn;
        }
        if (!no_room) {
            leave();
            return ok;
        }
    }
    no_room = !cpu;
    return false;
}

bool mtmd_gen_image_runner::encode(const uint8_t * rgba, int width, int height, int n_frames, std::vector<float> & latent) {
    const int    p = n_vae_patch, w = width / p, h = height / p;
    const size_t n_plane = (size_t) w * h, n_frame = n_plane * n_colors * p * p;
    std::vector<float> pixels(n_frame * n_frames);
    for (size_t i = 0; i < (size_t) width * height * n_frames; i++) {
        const int    x = (int) (i % width), y = (int) (i / width % height);
        const size_t cell = i / ((size_t) width * height) * n_frame + (size_t) (y / p) * w + x / p;
        for (int c = 0; c < n_colors; c++) {
            pixels[cell + ((c * p + x % p) * p + y % p) * n_plane] = rgba[i * 4 + c] / 127.5f - 1.0f;
        }
    }
    return run_vae(true, width, height, mtmd_gen_image_frame_groups(n_frames), pixels, latent);
}

bool mtmd_gen_image_runner::decode(const std::vector<float> & latent, int width, int height, int n_frames, uint8_t * rgba) {
    std::vector<float> pixels;
    if (!run_vae(false, width, height, std::vector<int>(1 + (n_frames - 1) / 4, 1), latent, pixels)) {
        return false;
    }
    if (!mtmd_gen_image_to_rgba(pixels, width, height, n_frames, n_vae_patch, n_colors, rgba)) {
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
    if (claim > 0.0 && took.size() > 1 && middles.empty()) { // the promise is for a whole step
        std::sort(took.begin() + 1, took.end()); // the first step loads kernels and records
        const double t = took[1 + (took.size() - 1) / 2];
        LOG_INF("%s: DECISION media_split: %.0f ms a step were promised, %.0f ms measured (%+.0f %%)\n", __func__, 1e3 * claim, 1e3 * t, 100.0 * (t / claim - 1.0));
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
    if (split || lanes) {
        LOG_WRN("%s: SLOW: the cards have no room for %s, one card goes on alone\n", __func__, stage.part == DECODER ? "the frames in turns" : lanes ? "their token rows" : "the parts of the matrices");
    }
    if (lanes) {
        stage.i_choice = 0; // one card, all its ways
    } else if (!stage.alone && stages.has_others(mtmd_gen_image_parts()[stage.part].name)) {
        stage.alone = true;
    } else {
        stage.i_choice++;
    }
    return enter_choice();
}

void mtmd_gen_image_runner::leave() {
    unplace();
    if (lanes) {
        lanes->done();
    }
    drop_middles(); // the graphs lay behind them
    no_middles = false;
    split.reset();
    if (lanes && from_home) {
        lanes->done();
        home       = std::move(lanes);
        home_cards = std::move(others);
        from_home  = false;
        card.share(home->front()); // for the stages that run on the first card alone
    }
    lanes.reset();
    others.reset();
    unplace();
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
        card.close();
        settled = false;
    }
}

void mtmd_gen_image_runner::drop_home() {
    if (home) {
        card.share(0);
        home.reset();
        home_cards.reset();
    }
}

std::vector<std::string> mtmd_gen_image_runner::all_prefixes() {
    std::vector<std::string> res;
    for (const auto & part : mtmd_gen_image_parts()) {
        res.insert(res.end(), part.prefixes.begin(), part.prefixes.end());
    }
    return res;
}

bool mtmd_gen_image_runner::settle(const std::function<bool()> & warm) {
    const int64_t t0 = ggml_time_us();
    if (model.reading.valid()) {
        model.reading.get(); // the weights are in RAM
    }
    stays = settled = false;
    end();
    double bytes = 0.0;
    for (const auto & [name, t] : model.cbx_tensors) {
        bytes += ggml_nbytes(t);
    }
    if (network_in_ram() == 0.0 || !card.layered() || bytes > (double) llama_layer_pool_room_fork(ggml_backend_get_device(backends.backend))) {
        return false;
    }
    stays = true;
    const bool ok = warm();
    leave();
    settled = ok && (home ? home->stands() : card.stands(model, all_prefixes(), {}));
    LOG_INF("%s: DECISION media_places: %s (%.2f s)\n", __func__, settled ? "the weights of all stages stay on the cards, no request moves them" :
            "the weights of all stages have no room on the card together with the text encoder, each request brings them stage by stage", (ggml_time_us() - t0) / 1e6);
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

std::vector<double> mtmd_gen_image_runner::seconds_of_a_step(mtmd_split_cards & s, const std::string & prefix, double bytes, bool at_start) {
    const auto & build = stage.together.empty() ? stage.graphs[0] : stage.together[0];
    const auto   few   = one_layer_of(weights, prefix);
    const int64_t t0 = ggml_time_us();
    const int all = model.hparams.n_layer, some[2] = { std::min(2, all), std::min(6, all) }; // the layers are alike: two lengths tell what one costs and what the rest does
    int rows = 0;
    for (const auto & t : stage.tokens) {
        rows += t.first;
    }
    std::vector<double> res;
    for (ggml_backend_t b : s.backends()) {
        lanes = std::make_unique<mtmd_lane_cards>(std::vector<ggml_backend_t>{ b }, backends.backend_cpu, 32768); // all rows on this card
        lanes->set_weights(few, { prefix });
        lanes->borders = { rows };
        double took[2] = { INFINITY, INFINITY };
        for (int n : { 1, 4, 16 }) {
            n_chunks = n;
            n_layers = some[1];
            if (!lanes->measure(build) || lanes->sent(0) > 0.0 || !lanes->lay(build)) {
                continue;
            }
            for (int k : { 1, 0 }) {
                n_layers = some[k];
                ggml_cgraph * gf = lanes->alloc(build, "");
                for (int i = 0; gf && i < 8; i++) { // the first run loads kernels, the second one is recorded; then until the clocks are up
                    const int64_t t1 = ggml_time_us();
                    if (ggml_backend_sched_graph_compute(lanes->get_sched(), gf) != GGML_STATUS_SUCCESS) {
                        break;
                    }
                    const double t = (ggml_time_us() - t1) / 1e6, before = took[k];
                    took[k] = std::min(before, t);
                    if (i > 2 && t > 0.99 * before) {
                        break;
                    }
                }
            }
            break;
        }
        n_layers = 0;
        lanes.reset();
        if (std::isinf(took[0]) || std::isinf(took[1])) {
            LOG_WRN("%s: the speed of %s stays unknown\n", __func__, ggml_backend_name(b));
            return {};
        }
        res.push_back(took[1] + (all > some[1] ? (took[1] - took[0]) / (some[1] - some[0]) * (all - some[1]) : 0.0));
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        const double timing = (ggml_time_us() - t0) / 1e6, link = llama_link_gbs_fork(dev) * 1e9;
        const char * o = llama_moe_get_opt("media-split");
        const double here = std::min(bytes, (double) llama_layer_pool_room_fork(dev));
        const double one  = mtmd_plan_one({ res[0], link / stage.graphs.size(), here }, bytes, mtmd_split_cards::ahead()); // what has no room is sent for each graph
        if (res.size() == 1 && !o && !at_start && link > 0.0 &&
            !mtmd_plan_worth_timing(n_steps, res[0], one - res[0], (int) s.n_cards(), timing, here / link)) {
            LOG_INF("%s: DECISION media_split: one card; its %d steps of %.0f ms are over before the other cards are timed and loaded\n", __func__, n_steps, 1e3 * res[0]);
            return {};
        }
    }
    LOG_INF("%s: a step with all weights on the card takes %.0f ms on the first one and %.0f ms on the last one, measured in %.1f s\n", __func__, 1e3 * res.front(), 1e3 * res.back(),
            (ggml_time_us() - t0) / 1e6);
    return res;
}

double mtmd_gen_image_runner::step_on_one_card(mtmd_split_cards & s, double bytes, const std::vector<double> & seconds) {
    const double room = (double) llama_layer_pool_room_fork(ggml_backend_get_device(backends.backend));
    double kept = 0.0;
    for (const auto & t : stage.tokens) {
        kept += 2.0 * model.hparams.n_layer * model.hparams.n_embd * t.second * ggml_type_size(GGML_TYPE_F16);
    }
    double res = std::numeric_limits<double>::infinity();
    for (const auto * graphs : { &stage.graphs, &stage.together }) { // passes one after the other, or each matrix once for all of them
        for (int n : { 1, 4, 16 }) {
            n_chunks = n;
            const double work = graphs->empty() ? room + 1.0 : (double) card.measure(*graphs); // with the places of the weights that go ahead
            if (work > room) {
                continue;
            }
            if (!s.measure(seconds, work)) {
                return 0.0; // unknown: it stays on one card
            }
            mtmd_plan_card c = s.speeds[0];
            if (kept > 0.0 && kept + work <= room) { // these tokens are computed in the first step only
                double all = 0.0, again = 0.0;
                for (const auto & t : stage.tokens) {
                    all   += t.first;
                    again += t.first - t.second;
                }
                c.compute *= again / all;
                c.room = std::max(0.0, c.room - kept);
            }
            c.link /= graphs->size(); // sent for each graph of the step
            res = std::min(res, mtmd_plan_one(c, bytes, mtmd_split_cards::ahead()));
            break;
        }
    }
    if (std::isinf(res)) {
        s.measure(seconds, room); // for the shares
    }
    return res;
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
    for (size_t j = 0; j < lanes->n_cards(); j++) {
        g.lanes.push_back({ &lanes->weights_of(j), lanes->borders[j] });
    }
    g.place = [this](size_t j, ggml_tensor * t) { lanes->place(j, t); };
}

double mtmd_gen_image_runner::step_on_rows(mtmd_split_cards & s) {
    if (s.speeds.size() != s.n_cards()) {
        return std::numeric_limits<double>::infinity();
    }
    const auto & build = stage.together.empty() ? stage.graphs[0] : stage.together[0];
    double res = std::numeric_limits<double>::infinity();
    std::vector<int> best;
    int best_chunks = 1;
    for (bool at_passes : { true, false }) {
        const auto borders = mtmd_plan_rows(s.speeds, stage.tokens, at_passes);
        if (borders.empty()) {
            continue;
        }
        lanes->borders = borders;
        for (int n : { 1, 4, 16 }) {
            n_chunks = n;
            if (!lanes->measure(build)) {
                continue;
            }
            std::vector<float>  shares;
            std::vector<double> sent, part;
            for (size_t j = 0; j < borders.size(); j++) {
                shares.push_back((borders[j] - (j == 0 ? 0 : borders[j - 1])) / (float) borders.back());
                sent.push_back(lanes->sent(j));
                part.push_back(sent.back() / lanes->whole());
            }
            // keys and values in half precision
            const double keys = 2.0 * sizeof(ggml_fp16_t) * model.hparams.n_embd * model.hparams.n_layer * mtmd_plan_rows_sent(borders, stage.tokens);
            const double t    = mtmd_plan_split(s.speeds, shares, sent, part, keys, mtmd_split_cards::ahead());
            if (t < res) {
                res         = t;
                best        = borders;
                best_chunks = n;
            }
            break;
        }
    }
    lanes->borders = best;
    n_chunks       = best_chunks;
    return res;
}

double mtmd_gen_image_runner::network_in_ram() const {
    const std::string & prefix = mtmd_gen_image_parts()[NETWORK].prefixes[0];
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

void mtmd_gen_image_runner::time_cards(running next) {
    const char * o = llama_moe_get_opt("media-split");
    if ((o && atoi(o) == 0) || !card.layered()) {
        return;
    }
    if (model.reading.valid()) {
        model.reading.get(); // the weights are in RAM
    }
    const double bytes = network_in_ram();
    mtmd_split_cards s(backends.backend, backends.backend_cpu);
    if (bytes == 0.0 || s.n_cards() < 2) {
        return;
    }
    leave();
    card.close();
    stage   = std::move(next);
    weights = model.cbx_tensors;
    auto seconds = seconds_of_a_step(s, mtmd_gen_image_parts()[NETWORK].prefixes[0], bytes, /* at_start */ true);
    if (!seconds.empty()) {
        const auto [rows_new, rows_all] = rows_of_a_step();
        timed[rows_new] = { rows_all, std::move(seconds) };
    }
    leave();
    stage = {};
    layouts.clear();
    n_text.clear();
    n_chunks = 1;
    for (ggml_backend_t b : s.backends()) {
        llama_layer_pool_room_fork(ggml_backend_get_device(b)); // opens the pools again: the first request finds them
    }
}

// the network on all cards at once, when that is calculated to be faster: parts of its matrices, or parts of the rows of its tokens. --moe media-split=0: never,
// =1: the matrices in any case, =2: the rows
bool mtmd_gen_image_runner::enter_split() {
    const char * o = llama_moe_get_opt("media-split");
    const bool forced = o && atoi(o) != 0;
    if (stage.part != NETWORK || stage.one_card || (o && !forced) || !card.layered()) {
        return false;
    }
    stage.one_card = true; // until it stands
    if (home && enter_home_rows()) {
        return true;
    }
    if (settled) {
        return false; // one card, as the start decided
    }
    const std::string & prefix = mtmd_gen_image_parts()[NETWORK].prefixes[0];
    const double bytes = network_in_ram();
    if (bytes == 0.0) {
        return false;
    }
    auto s = std::make_unique<mtmd_split_cards>(backends.backend, backends.backend_cpu);
    if (s->n_cards() < 2) {
        return false;
    }
    leave();
    card.close(); // its room goes back to the pool of the card
    weights  = model.cbx_tensors;
    std::vector<double> seconds;
    const auto [rows_new, rows_all] = rows_of_a_step();
    if (const auto it = timed.find(rows_new); it != timed.end()) {
        for (double t : it->second.seconds) {
            seconds.push_back(t * rows_all / it->second.rows); // the text has another length
        }
    } else {
        seconds = seconds_of_a_step(*s, prefix, bytes, /* at_start */ false);
    }
    const double one = step_on_one_card(*s, bytes, seconds);
    const int    way = forced ? atoi(o) : 0;
    double by_rows = std::numeric_limits<double>::infinity();
    if (way != 1) {
        lanes = std::make_unique<mtmd_lane_cards>(s->backends(), backends.backend_cpu, 32768);
        lanes->set_weights(weights, { prefix });
        by_rows = step_on_rows(*s);
    }
    card_seconds.clear();
    for (const auto & c : s->speeds) {
        card_seconds.push_back(c.compute);
    }
    std::vector<int> borders = lanes ? lanes->borders : std::vector<int>();
    const int row_chunks = n_chunks;
    lanes.reset();
    auto take_rows = [&](std::unique_ptr<mtmd_split_cards> cards) {
        lanes = std::make_unique<mtmd_lane_cards>(cards->backends(), backends.backend_cpu, 32768);
        others = std::move(cards);
        lanes->set_weights(weights, stays ? all_prefixes() : std::vector<std::string>{ prefix });
        lanes->borders = borders;
        n_chunks = row_chunks;
        const auto & build = stage.together.empty() ? stage.graphs[0] : stage.together[0];
        if (lanes->measure(build) && lanes->lay(build)) {
            from_home    = stays;
            home_tokens  = stage.tokens;
            home_borders = borders;
            home_chunks  = n_chunks;
            return true;
        }
        lanes.reset();
        others.reset();
        return false;
    };
    std::string of_cards; // what the claims are calculated from
    for (const auto & c : s->speeds) {
        char buf[96];
        snprintf(buf, sizeof(buf), "%s%.0f ms and %.1f GB/s, room for %.0f MiB", of_cards.empty() ? "" : "; ", 1e3 * c.compute, c.link / 1e9, c.room / 1048576.0);
        of_cards += buf;
    }
    auto say = [&](const char * what, double all, double word) {
        claim = std::isinf(word) ? 0.0 : word;
        LOG_INF("%s: DECISION media_split: %s; a step is calculated to take %.0f ms on one card, %.0f ms on parts of the matrices, %.0f ms on parts of the token rows%s. The whole step on each card: %s\n", __func__,
                what, 1e3 * one, 1e3 * all, 1e3 * by_rows, forced ? " (forced)" : "", of_cards.c_str());
    };
    if (way == 2) {
        say("token rows", 0.0, by_rows);
        if (std::isinf(by_rows)) {
            LOG_WRN("%s: the cards have no room for the rows, or their speed is unknown\n", __func__);
            return false;
        }
        return take_rows(std::move(s));
    }
    for (; stage.i_choice < stage.choices.size() && !stage.choices[stage.i_choice].cpu; stage.i_choice++) {
        const choice & c = stage.choices[stage.i_choice];
        if (c.kept || !c.weights) {
            continue; // shortcut: the rows of the text are computed in each step, they are few; keep them when long texts come
        }
        n_chunks = c.n_chunks;
        split    = std::move(s); // the graphs ask for it
        const auto & graphs = stage.graphs_of(c);
        const char * o_pass = llama_moe_get_opt("media-passes");
        if (c.together && o_pass && atoi(o_pass) == 0) {
            s = std::move(split);
            continue;
        }
        if (split->prepare(weights, prefix, model.hparams.n_embd / model.hparams.n_head, graphs) && (!c.together || split->sent() > 0)) {
            const bool   known = split->speeds.size() == split->n_cards();
            const double all   = known ? split->seconds(graphs.size()) : std::numeric_limits<double>::infinity();
            double load = 0.0; // the weights of the other cards, once: the longest way, the cards load at once. No request pays for what the start places
            for (size_t j = 1; known && !stays && j < split->speeds.size(); j++) {
                load = std::max(load, std::min(bytes, split->speeds[j].room) / split->speeds[j].link);
            }
            const int    pick  = forced ? (int) MTMD_PLAN_MATRICES : way_pick({ n_steps * one, n_steps * all + load, n_steps * by_rows + load });
            const bool   rows  = pick == MTMD_PLAN_ROWS;
            const bool   takes = pick == MTMD_PLAN_MATRICES || (pick == MTMD_PLAN_ONE && std::isinf(one));   // one card cannot run it: the parts are tried without a claim
            say(rows ? "token rows" : takes ? "matrices" : "one card", all, rows ? by_rows : takes ? all : one);
            if (rows) {
                s = std::move(split);
                s->close();
                if (take_rows(std::move(s))) {
                    return true;
                }
                break;
            }
            if (!takes) {
                break;
            }
            if (split->place()) {
                stage.one_card = false;
                return true;
            }
        }
        s = std::move(split);
    }
    split.reset();
    stage.i_choice = 0;
    n_chunks = 1;
    return false;
}

// the rows of the tokens on the cards that hold the weights since the start: only the borders depend on the request
bool mtmd_gen_image_runner::enter_home_rows() {
    leave();
    weights   = model.cbx_tensors;
    lanes     = std::move(home);
    others    = std::move(home_cards);
    from_home = true;
    lanes->what = "token rows";
    if (stage.tokens != home_tokens) {
        if (std::isinf(step_on_rows(*others))) {
            LOG_WRN("%s: the cards have no room for the rows of this request\n", __func__);
            leave();
            drop_home();
            settled = false; // planned anew
            return false;
        }
        home_tokens  = stage.tokens;
        home_borders = lanes->borders;
        home_chunks  = n_chunks;
    }
    lanes->borders = home_borders;
    n_chunks       = home_chunks;
    const auto & build = stage.together.empty() ? stage.graphs[0] : stage.together[0];
    if (lanes->measure(build) && lanes->stands()) {
        return true;
    }
    LOG_WRN("%s: SLOW: this request needs more room than the start kept, the weights are laid out again\n", __func__);
    leave();
    drop_home();
    settled = false;
    return false;
}

// --moe media-frames=0: never, =1: in any case
bool mtmd_gen_image_runner::enter_frames() {
    const char * o = llama_moe_get_opt("media-frames");
    const bool forced = o && atoi(o) != 0;
    if (stage.part != DECODER || !stage.make_kept || stage.one_card || (o && !forced) || !card.layered()) {
        return false;
    }
    stage.one_card = true; // tried once
    const std::string & prefix = mtmd_gen_image_parts()[DECODER].prefixes[0];
    for (const auto & [name, t] : model.cbx_tensors) {
        if (name.rfind(prefix, 0) == 0 && (!t->buffer || model.drive_offsets.count(name))) {
            return false; // only the drive holds it
        }
    }
    auto s = std::make_unique<mtmd_split_cards>(backends.backend, backends.backend_cpu);
    // each card computes as many frames as the first one: a card that needs n times as long for a frame makes n cards as slow as one
    const size_t n = s->n_cards();
    const bool timed = card_seconds.size() == n;
    const double slowest = timed ? *std::max_element(card_seconds.begin(), card_seconds.end()) / card_seconds[0] : 1.0;
    if (n < 2) {
        return false;
    }
    LOG_INF("%s: DECISION media_frames: %s; the slowest of %d cards needs %.2f times as long as the first one (%s)\n", __func__,
            forced || slowest < n ? "the cards take turns with the frames" : "one card", (int) n, slowest, timed ? "timed with the network" : "cards of one make, not timed");
    if (!forced && slowest >= n) {
        return false;
    }
    leave();
    if (!home) {
        card.close(); // its room goes back to the pool of the card
    }
    weights = model.cbx_tensors;
    auto & kept = card.parts["kept"];
    ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * 2 * model.cbx_tensors.size(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    kept.ctx.reset(ggml_init(params));
    history.in_ram = true;
    history.turn   = 0;
    stage.make_kept(kept.ctx.get());
    buf_kept.reset(ggml_backend_alloc_ctx_tensors_from_buft(kept.ctx.get(), ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends.backend))));
    if (!buf_kept) {
        return false;
    }
    const auto & build = stage.graphs.back();
    std::vector<int> turns(n);
    std::iota(turns.begin(), turns.end(), 1);
    if (home) { // it holds the decoder on each card
        lanes     = std::move(home);
        others    = std::move(home_cards);
        from_home = true;
        lanes->what    = "frames in turns";
        lanes->borders = turns;
        if (lanes->measure(build) && lanes->stands()) {
            return true;
        }
        leave();
        return false; // the next choice cleans up
    }
    lanes = std::make_unique<mtmd_lane_cards>(s->backends(), backends.backend_cpu, 32768);
    others = std::move(s);
    lanes->what = "frames in turns";
    lanes->set_weights(weights, { prefix });
    lanes->borders = turns;
    if (lanes->measure(build) && lanes->sent(0) == 0.0 && lanes->lay(build)) {
        return true;
    }
    LOG_WRN("%s: the cards have no room for the frames in turns, one card goes on alone\n", __func__);
    return false; // the next choice cleans up
}

bool mtmd_gen_image_runner::enter_choice() {
    if (enter_split() || enter_frames()) {
        return true;
    }
    const auto & part   = mtmd_gen_image_parts()[stage.part];
    for (; stage.i_choice < stage.choices.size(); stage.i_choice++) {
        const choice & c = stage.choices[stage.i_choice];
        leave();
        card.on_cpu = c.cpu;
        const bool layered = card.layered();
        const bool pooled  = card.pooled() || layered;
        if ((!pooled || layered) && !c.cpu && !c.weights) {
            continue; // where the weights are does not depend on the choice, so it was tried already
        }
        n_chunks = c.n_chunks;
        const bool with_weights = pooled && !layered && c.weights;
        if (c.cpu) {
            drop_home();
            card.lift();
            LOG_WRN("%s: SLOW: the card has no room for the work memory of the %s, it runs on the CPU\n", __func__, part.name);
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
                // two cards, 2026-12-28). A layout that has room for the decoder stays, with the network in it
                prefixes[NETWORK].clear();
                prefixes[ENCODER].clear();
            }
            if (!card.lay(model, prefixes, stage.part, stage.graphs_of(c), whole)) {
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
    mtmd_read_from_drive(model.drive_path, std::move(tensors), dev);
}

//
// the graphs of the stages
//

ggml_cgraph * mtmd_gen_image_runner::build_vae(bool encode, int width, int height, int n_frames, bool first) {
    auto g = std::make_unique<mtmd_graph_wan_vae>(weights, card.parts.count("kept") ? &history : nullptr);
    set_lanes(*g);
    ggml_cgraph * gf = encode ? g->build_encode(width, height, n_frames, first) : g->build_decode(width, height, n_frames, first);
    graph = std::move(g);
    return gf;
}

ggml_cgraph * mtmd_gen_image_runner::build_network(size_t from, size_t to) {
    auto g = std::make_unique<mtmd_graph_qwen_image>(model, weights);
    g->n_chunks = n_chunks;
    g->n_layers = n_layers;
    set_lanes(*g);
    g->mid = mid;
    std::vector<mtmd_gen_image_pass> passes;
    for (size_t i = from; i < to; i++) {
        passes.push_back({ layouts[i], n_text[i], prefixes.empty() ? nullptr : &prefixes[i] });
    }
    ggml_cgraph * gf = g->build_velocity(passes);
    graph = std::move(g);
    return gf;
}

ggml_cgraph * mtmd_gen_image_runner::build_network_video(int n_tokens, int n_given) {
    auto g = std::make_unique<mtmd_graph_wan>(model, weights);
    g->n_chunks = n_chunks;
    g->n_layers = n_layers;
    g->split    = split != nullptr;
    g->mid = mid;
    set_lanes(*g);
    ggml_cgraph * gf = g->build_velocity(n_tokens, n_given);
    graph = std::move(g);
    return gf;
}

mtmd_gen_image_runner::running mtmd_gen_image_runner::steps_of(const std::vector<const mtmd_gen_image_layout *> & layouts, const std::vector<int> & n_text) {
    this->layouts = layouts;
    this->n_text  = n_text;
    running next;
    next.part    = NETWORK;
    next.choices = network_choices(/* with_kept */ true, /* with_together */ layouts.size() > 1);
    for (size_t i = 0; i < layouts.size(); i++) {
        next.graphs.push_back([=]() { return build_network(i, i + 1); });
        next.tokens.emplace_back(layouts[i]->n_tokens(), layouts[i]->n_prefix);
    }
    if (layouts.size() > 1) {
        next.together.push_back([this]() { return build_network(0, this->layouts.size()); });
    }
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

void mtmd_gen_image_runner::begin_steps(const std::vector<const mtmd_gen_image_layout *> & layouts, const std::vector<int> & n_text) { enter(steps_of(layouts, n_text)); }
void mtmd_gen_image_runner::begin_steps_video(int n_tokens, int n_given) { enter(steps_of_video(n_tokens, n_given)); }
void mtmd_gen_image_runner::time_cards(const std::vector<const mtmd_gen_image_layout *> & layouts, const std::vector<int> & n_text) { time_cards(steps_of(layouts, n_text)); }
void mtmd_gen_image_runner::time_cards_video(int n_tokens, int n_given) { time_cards(steps_of_video(n_tokens, n_given)); }

mtmd_gen_image_runner::running mtmd_gen_image_runner::steps_of_video(int n_tokens, int n_given) {
    running next;
    next.part    = NETWORK;
    next.choices = network_choices(/* with_kept */ false, /* with_together */ false);
    next.graphs.push_back([=]() { return build_network_video(n_tokens, n_given); });
    next.tokens.emplace_back(n_tokens, 0);
    return next;
}

mtmd_gen_image_runner::kept_middle * mtmd_gen_image_runner::middle_of(const void * key, int n_rows) {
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
    const size_t n = lanes ? lanes->n_cards() : 1;
    for (size_t j = 0; j < n; j++) {
        const int rows = lanes ? lanes->borders[j] - (j == 0 ? 0 : lanes->borders[j - 1]) : n_rows;
        ggml_init_params params = { /*.mem_size =*/ ggml_tensor_overhead() * 2, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
        m->ctx.emplace_back(ggml_init(params));
        for (auto * list : { &m->of.seen, &m->of.added }) {
            list->push_back(ggml_new_tensor_2d(m->ctx.back().get(), GGML_TYPE_F32, model.hparams.n_embd, rows));
        }
        auto hold = std::make_unique<mtmd_pool_hold>();
        if (!hold->take(ggml_backend_get_device(lanes ? others->backends()[j] : backends.backend), m->ctx.back().get())) {
            return nullptr;
        }
        m->holds.push_back(std::move(hold));
    }
    middles.emplace_back(key, std::move(m));
    return middles.back().second.get();
}

bool mtmd_gen_image_runner::compute_network(const std::function<ggml_cgraph * ()> & build, const inputs & inp, const void * key, int n_rows, bool again,
        std::vector<float> & out, bool & no_room, const std::string & as) {
    const double allowed = mtmd_step_reuse_allowed();
    // shortcut: not with the matrices divided over cards; add their parts of the rows when that way is picked
    const bool may = allowed > 0.0 && again && !no_middles && model.hparams.n_layer > 2 && !split && !card.on_cpu && (lanes || card.pooled());
    kept_middle * m = may ? middle_of(key, n_rows) : nullptr;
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

    const float times[2] = { time * 1000.0f, 0.0f }; // the prefix is always seen as free of noise
    std::vector<int32_t> pos[3];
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
        n_out.push_back((size_t) (layout.n_tokens() - layout.n_prefix) * n_channels);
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
            rows.insert(rows.end(), texts[p], texts[p] + (size_t) n_text[p] * model.hparams.projection_dim);
        }
        base += layout.n_tokens() - first;
    }
    inputs inp = { { "inp_latent", bytes_of(latents) }, { "inp_time", { times, sizeof(times) } } };
    for (int i = 0; i < 3; i++) {
        inp.push_back({ "inp_pos_" + std::to_string(i), bytes_of(pos[i]) });
    }
    if (!reuse) {
        inp.push_back({ "inp_text", bytes_of(rows) });
    }
    for (const auto & [name, mask] : masks) {
        inp.push_back({ name, bytes_of(mask) });
    }

    std::vector<float> all;
    // a pass that fills the kept rows and one that reads them are two graphs
    const std::string as = "passes " + std::to_string(from) + " to " + std::to_string(to) + (reuse ? " kept" : "") + " in " + std::to_string(n_chunks);
    if (!compute_network([&]() { return build_network(from, to); }, inp, texts[from], base, reuse || prefixes.empty(), all, no_room, as)) {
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

bool mtmd_gen_image_runner::velocity(const std::vector<float> & latent, const std::vector<const float *> & texts, float time, std::vector<std::vector<float>> & out) {
    out.resize(layouts.size());
    const int64_t t0 = ggml_time_us();
    while (true) {
        const size_t n = lanes || stage.choices[stage.i_choice].together ? layouts.size() : 1;
        bool ok = true, no_room = false;
        for (size_t i = 0; ok && i < layouts.size(); i += n) {
            ok = run_passes(i, i + n, latent, texts, time, out, no_room);
        }
        if (ok || !no_room || !enter_smaller()) {
            took.push_back((ggml_time_us() - t0) / 1e6);
            return ok;
        }
    }
}

bool mtmd_gen_image_runner::velocity_video(const std::vector<float> & latent, int n_given, const std::vector<int32_t> pos[3], const float * text, int n_text, float time, std::vector<float> & out) {
    const int n_tokens = (int) pos[0].size();
    const size_t n_embd_text = model.hparams.projection_dim;
    std::vector<float> rows(n_embd_text * mtmd_graph_wan::n_text, 0.0f);
    std::copy_n(text, n_embd_text * n_text, rows.begin());
    const float times[2] = { time * 1000.0f, 0.0f };
    const inputs inp = {
        { "inp_latent", bytes_of(latent) },
        { "inp_text",   bytes_of(rows) },
        { "inp_time",   { times, sizeof(float) * (n_given > 0 ? 2 : 1) } },
        { "inp_pos_0",  bytes_of(pos[0]) },
        { "inp_pos_1",  bytes_of(pos[1]) },
        { "inp_pos_2",  bytes_of(pos[2]) },
    };
    bool no_room = false;
    const int64_t t0 = ggml_time_us();
    const auto as = [&]() { return "clip of " + std::to_string(n_tokens) + ", " + std::to_string(n_given) + " given, in " + std::to_string(n_chunks); };
    const auto build = [&]() { return build_network_video(n_tokens, n_given); };
    bool ok = compute_network(build, inp, text, n_tokens, true, out, no_room, as());
    while (no_room && enter_smaller()) {
        ok = compute_network(build, inp, text, n_tokens, true, out, no_room, as());
    }
    took.push_back((ggml_time_us() - t0) / 1e6);
    return ok;
}
