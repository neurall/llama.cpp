#include "mtmd-gen-image.h"

#include "ggml-backend.h"
#include "mtmd-impl.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

std::vector<float> mtmd_gen_image_sigmas(int n_steps, int n_tokens, float shift) {
    // the shift grows with the picture, on a line through these two points
    const float base_shift = 0.5f, max_shift = 0.9f;
    const float base_tokens = 256.0f, max_tokens = 8192.0f;
    const float terminal = 0.02f; // noise level of the last step

    const float slope = (max_shift - base_shift) / (max_tokens - base_tokens);
    if (shift <= 0.0f) {
        shift = std::exp((float) n_tokens * slope + base_shift - slope * base_tokens);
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

std::vector<float> mtmd_gen_image_philox(uint64_t seed, size_t n) {
    static constexpr float to_unit = 2.3283064e-10f; // 1 / 2^32
    static constexpr float two_pi  = 6.2831855f;
    std::vector<float> res(n);
    for (size_t i = 0; i < n; i++) {
        uint32_t c[4] = { 0, 0, (uint32_t) i, (uint32_t) ((uint64_t) i >> 32) };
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

//
// schedules and samplers
//

// noise level of one of the 1000 levels of the training, with the shift
static float level_sigma(float level, float shift) {
    const float t = (level + 1.0f) / 1000.0f;
    return shift * t / (1.0f + (shift - 1.0f) * t);
}

// evenly spaced from the highest level to the lowest one, both are used
static float schedule_discrete(int i, int n_steps, float shift) {
    return level_sigma(n_steps == 1 ? 999.0f : 999.0f - 999.0f / (n_steps - 1) * i, shift);
}

// evenly spaced from the highest level on, 0 would be the next one after the last step
static float schedule_simple(int i, int n_steps, float shift) {
    return level_sigma(999.0f - (int) (i * (1000.0f / n_steps)), shift);
}

static const std::pair<const char *, float (*)(int, int, float)> schedules[] = {
    { "discrete", schedule_discrete },
    { "simple",   schedule_simple   },
};

std::vector<float> mtmd_gen_image_schedule(const std::string & name, int n_steps, float shift) {
    std::vector<float> res;
    for (const auto & [key, sigma] : schedules) {
        if (name == key) {
            for (int i = 0; i < n_steps; i++) {
                res.push_back(sigma(i, n_steps, shift));
            }
            res.push_back(0.0f);
        }
    }
    return res;
}

static bool sample_euler(std::vector<float> & x, const std::vector<float> & sigmas, const mtmd_gen_image_predict & predict) {
    std::vector<float> v;
    for (size_t i = 0; i + 1 < sigmas.size(); i++) {
        if (!predict(x, sigmas[i], (int) i, v)) {
            return false;
        }
        for (size_t j = 0; j < x.size(); j++) {
            x[j] += v[j] * (sigmas[i + 1] - sigmas[i]);
        }
    }
    return true;
}

static const std::pair<const char *, mtmd_gen_image_sampler> samplers[] = {
    { "euler", sample_euler },
};

mtmd_gen_image_sampler mtmd_gen_image_sampler_get(const std::string & name) {
    for (const auto & [key, sampler] : samplers) {
        if (name == key) {
            return sampler;
        }
    }
    return nullptr;
}

//
// mtmd_gen_image_runner
//

mtmd_gen_image_runner::mtmd_gen_image_runner(const mtmd_model & model, mtmd_backends & backends, int n_threads)
        : model(model), backends(backends), n_threads(n_threads) {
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

bool mtmd_gen_image_runner::compute(const std::function<ggml_cgraph * ()> & build, const inputs & inp, std::vector<float> & out, bool * no_room) {
    ggml_backend_sched_t sched = backends.sched.get();
    ggml_backend_sched_reset(sched);
    mtmd_pool_lease lease;
    ggml_cgraph * gf = backends.alloc_graph(build, lease);
    if (!gf) {
        LOG_ERR("%s: failed to allocate compute graph\n", __func__);
        return false;
    }
    if (no_room && held && held->hold.dev && !lease.dev) {
        *no_room = true;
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
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }
    ggml_tensor * t = ggml_graph_get_tensor(gf, "out");
    out.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    return true;
}

template <typename T>
static std::pair<const void *, size_t> bytes_of(const std::vector<T> & v) {
    return { v.data(), v.size() * sizeof(T) };
}

bool mtmd_gen_image_runner::run_groups(bool encode, int width, int height, const std::vector<int> & groups, const std::vector<float> & inp, std::vector<float> & out) {
    const char * inp_name = encode ? "inp_pixels" : "inp_latent";
    auto build = [&](mtmd_graph_wan_vae & g, int n_frames, bool first) {
        return encode ? g.build_encode(width, height, n_frames, first) : g.build_decode(width, height, n_frames, first);
    };
    int n_frames = 0;
    for (int n : groups) {
        n_frames += n;
    }
    const size_t n_frame = inp.size() / n_frames; // values of an input frame

    // without room for the weights of the VAE beside the history they are copied for each group
    bool no_room = true;
    for (int with_weights = 1; with_weights >= 0 && no_room; with_weights--) {
        no_room = false;
        out.clear();
        if (groups.size() > 1) {
            const bool ok = hold_tensors(with_weights ? "v.gen.vae." : nullptr, model.cbx_tensors.size(), [&](ggml_context * ctx) {
                // a graph that is not run creates the history
                held->history.ctx = ctx;
                mtmd_graph_wan_vae g(model.cbx_tensors, &held->history);
                build(g, groups.back(), false);
                held->history.ctx = nullptr;
            });
            if (!ok) {
                no_room = true;
                continue;
            }
            size_t n_bytes = 0;
            for (const auto & [name, t] : held->history.frames) {
                ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
                n_bytes += ggml_nbytes(t);
            }
            LOG_INF("%s: %.1f MiB for the last frames that the convolutions keep\n", __func__, n_bytes / 1048576.0);
        }
        size_t i_frame = 0;
        for (size_t i = 0; i < groups.size(); i++) {
            std::unique_ptr<mtmd_graph_wan_vae> g;
            std::vector<float> part;
            const bool ok = compute([&]() {
                g = std::make_unique<mtmd_graph_wan_vae>(held && !held->weights.empty() ? held->weights : model.cbx_tensors, held ? &held->history : nullptr);
                return build(*g, groups[i], i == 0);
            }, { { inp_name, { inp.data() + i_frame * n_frame, groups[i] * n_frame * sizeof(float) } } }, part, &no_room);
            if (no_room) {
                break;
            }
            if (!ok) {
                held.reset();
                return false;
            }
            out.insert(out.end(), part.begin(), part.end());
            i_frame += groups[i];
        }
        held.reset();
    }
    if (no_room) {
        LOG_ERR("%s: no room on the card for the frames that the convolutions keep, a smaller picture needs less\n", __func__);
    }
    return !no_room;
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
    return run_groups(true, width, height, mtmd_gen_image_frame_groups(n_frames), pixels, latent);
}

bool mtmd_gen_image_runner::decode(const std::vector<float> & latent, int width, int height, int n_frames, uint8_t * rgba) {
    std::vector<float> pixels;
    if (!run_groups(false, width, height, std::vector<int>(1 + (n_frames - 1) / 4, 1), latent, pixels)) {
        return false;
    }
    const int    p = n_vae_patch, w = width / p, h = height / p;
    const size_t n_plane = (size_t) w * h, n_frame = n_plane * n_colors * p * p;
    GGML_ASSERT(pixels.size() == n_frame * n_frames);
    for (size_t i = 0; i < (size_t) width * height * n_frames; i++) {
        const int    x = (int) (i % width), y = (int) (i / width % height);
        const size_t cell = i / ((size_t) width * height) * n_frame + (size_t) (y / p) * w + x / p;
        rgba[i * 4 + 3] = 255;
        for (int c = 0; c < n_colors; c++) {
            const float v = (pixels[cell + ((c * p + x % p) * p + y % p) * n_plane] + 1.0f) * 127.5f;
            if (!std::isfinite(v)) {
                LOG_ERR("%s: the decoded picture holds a value that is not a number\n", __func__);
                return false;
            }
            rgba[i * 4 + c] = (uint8_t) std::lround(std::min(std::max(v, 0.0f), 255.0f));
        }
    }
    return true;
}

bool mtmd_gen_image_runner::hold_tensors(const char * prefix, size_t n_tensors, const std::function<void(ggml_context *)> & add) {
    held.reset(); // before the next one takes its place
    ggml_backend_dev_t dev = ggml_backend_get_device(backends.backend);
    const bool pooled = mtmd_pool_on(dev);
    held = std::make_unique<mtmd_gen_image_held>();
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (model.cbx_tensors.size() + n_tensors),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    held->ctx.reset(ggml_init(params));
    ggml_context * ctx = held->ctx.get();
    if (pooled && prefix) { // else they are on the card already
        for (const auto & [name, t] : model.cbx_tensors) {
            if (name.rfind(prefix, 0) == 0) {
                held->weights[name] = ggml_dup_tensor(ctx, t);
                ggml_set_name(held->weights[name], name.c_str());
            }
        }
    }
    add(ctx);
    if (!pooled) {
        held->buf.reset(ggml_backend_alloc_ctx_tensors(ctx, backends.backend));
        if (!held->buf) {
            held.reset();
        }
        return held != nullptr;
    }
    if (!held->hold.take(dev, ctx)) {
        held.reset();
        return false;
    }
    const int64_t t_start = ggml_time_ms();
    size_t n_bytes = 0;
    for (const auto & [name, t] : held->weights) {
        const ggml_tensor * src = model.cbx_tensors.at(name);
        GGML_ASSERT(ggml_backend_buffer_is_host(src->buffer)); // with a pool the weights wait in pinned memory
        ggml_backend_tensor_set(t, src->data, 0, ggml_nbytes(t));
        n_bytes += ggml_nbytes(t);
    }
    LOG_INF("%s: %.1f MiB of weights in the pool, copied in %d ms\n", __func__, n_bytes / 1048576.0, (int) (ggml_time_ms() - t_start));
    return true;
}

void mtmd_gen_image_runner::hold(hold_level wanted) {
    held.reset();
    const bool pooled = mtmd_pool_on(ggml_backend_get_device(backends.backend));
    for (level = wanted; level > HOLD_NONE; level = (hold_level) (level - 1)) {
        if (level == HOLD_WEIGHTS && !pooled) {
            continue; // they are on the card already
        }
        const int n_layer = model.hparams.n_layer;
        if (hold_tensors("v.gen.dit.", 2 * n_layer * layouts.size(), [&](ggml_context * ctx) {
                const int n_head = model.hparams.n_head;
                for (size_t i = 0; level == HOLD_ALL && i < layouts.size(); i++) {
                    held->prefixes.emplace_back();
                    auto & p = held->prefixes.back();
                    for (int il = 0; il < n_layer; il++) {
                        p.k.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, model.hparams.n_embd / n_head, n_head, layouts[i]->n_prefix));
                        p.v.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, model.hparams.n_embd / n_head, n_head, layouts[i]->n_prefix));
                    }
                }
            })) {
            LOG_INF("%s: all steps share what is on the card, %s the keys and values of the prompt\n", __func__, level == HOLD_ALL ? "with" : "without");
            return;
        }
    }
    if (pooled) {
        LOG_WRN("%s: SLOW: the pool has no room for the image model, its weights are copied for each step\n", __func__);
    }
}

void mtmd_gen_image_runner::begin_steps(const std::vector<const mtmd_gen_image_layout *> & layouts) {
    this->layouts = layouts;
    hold(layouts.empty() ? HOLD_WEIGHTS : HOLD_ALL);
}

bool mtmd_gen_image_runner::velocity(size_t i_layout, const std::vector<float> & latent, const float * text, int n_text, float time, std::vector<float> & out) {
    const mtmd_gen_image_layout & layout = *layouts[i_layout];
    mtmd_gen_image_prefix * prefix = held && !held->prefixes.empty() ? &held->prefixes[i_layout] : nullptr;
    const bool reuse = prefix && prefix->filled;
    const int  first = reuse ? layout.n_prefix : 0;

    const float times[2] = { time * 1000.0f, 0.0f }; // the prefix is always seen as free of noise
    inputs inp = { { "inp_time", { times, sizeof(times) } } };
    for (int i = 0; i < 3; i++) {
        inp.push_back({ "inp_pos_" + std::to_string(i), { layout.pos[i].data() + first, sizeof(int32_t) * (layout.n_tokens() - first) } });
    }
    std::vector<std::vector<ggml_fp16_t>> masks;
    if (reuse) {
        const size_t n = (size_t) (layout.n_tokens() - first) * n_channels; // the noisy picture is the last one
        inp.push_back({ "inp_latent", { latent.data() + latent.size() - n, sizeof(float) * n } });
    } else {
        inp.push_back({ "inp_latent", bytes_of(latent) });
        inp.push_back({ "inp_text",   { text, sizeof(float) * n_text * model.hparams.projection_dim } });
        masks.reserve(layout.segments.size()); // the inputs keep pointers to them
        const ggml_fp16_t hidden = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        for (const auto & s : layout.segments) {
            if (s.image >= 0) {
                continue;
            }
            std::vector<ggml_fp16_t> mask((size_t) s.end * (s.end - s.start), ggml_fp32_to_fp16(0.0f));
            for (int q = s.start; q < s.end; q++) {
                std::fill(mask.begin() + (size_t) (q - s.start) * s.end + q + 1, mask.begin() + (size_t) (q - s.start + 1) * s.end, hidden);
            }
            masks.push_back(std::move(mask));
            inp.push_back({ "inp_mask_" + std::to_string(s.start), bytes_of(masks.back()) });
        }
    }

    bool no_room = false;
    std::unique_ptr<mtmd_graph_qwen_image> g;
    const bool ok = compute([&]() {
        g = std::make_unique<mtmd_graph_qwen_image>(model, held && !held->weights.empty() ? held->weights : model.cbx_tensors);
        return g->build_velocity(layout, n_text, prefix);
    }, inp, out, &no_room);
    if (no_room) {
        hold((hold_level) (level - 1));
        return velocity(i_layout, latent, text, n_text, time, out);
    }
    if (ok && prefix) {
        prefix->filled = true;
    }
    return ok;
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
    while (true) {
        bool no_room = false;
        std::unique_ptr<mtmd_graph_wan> g;
        const bool ok = compute([&]() {
            g = std::make_unique<mtmd_graph_wan>(model, held && !held->weights.empty() ? held->weights : model.cbx_tensors);
            return g->build_velocity(n_tokens, n_given);
        }, inp, out, &no_room);
        if (!no_room) {
            return ok;
        }
        hold(HOLD_NONE);
    }
}
