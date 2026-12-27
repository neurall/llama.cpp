#include "mtmd-gen-image.h"

#include "ggml-backend.h"
#include "mtmd-impl.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

std::vector<float> mtmd_gen_image_sigmas(int n_steps, int n_tokens) {
    // the shift grows with the picture, on a line through these two points
    const float base_shift = 0.5f, max_shift = 0.9f;
    const float base_tokens = 256.0f, max_tokens = 8192.0f;
    const float terminal = 0.02f; // noise level of the last step

    const float slope = (max_shift - base_shift) / (max_tokens - base_tokens);
    const float shift = std::exp((float) n_tokens * slope + base_shift - slope * base_tokens);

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

//
// mtmd_gen_image_runner
//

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

bool mtmd_gen_image_runner::encode(const uint8_t * rgba, int width, int height, std::vector<float> & latent) {
    const size_t n_pixels = (size_t) width * height;
    std::vector<float> pixels(n_pixels * 4);
    for (size_t i = 0; i < n_pixels; i++) {
        for (int c = 0; c < 4; c++) {
            pixels[c * n_pixels + i] = rgba[i * 4 + c] / 127.5f - 1.0f;
        }
    }
    std::unique_ptr<mtmd_graph_qwen_image> g;
    return compute([&]() {
        g = std::make_unique<mtmd_graph_qwen_image>(model, model.cbx_tensors);
        return g->build_encode(width, height);
    }, { { "inp_pixels", bytes_of(pixels) } }, latent);
}

bool mtmd_gen_image_runner::decode(const std::vector<float> & latent, int width, int height, std::vector<uint8_t> & rgba) {
    std::unique_ptr<mtmd_graph_qwen_image> g;
    std::vector<float> pixels;
    if (!compute([&]() {
            g = std::make_unique<mtmd_graph_qwen_image>(model, model.cbx_tensors);
            return g->build_decode(width, height);
        }, { { "inp_latent", bytes_of(latent) } }, pixels)) {
        return false;
    }
    const size_t n_pixels = (size_t) width * height;
    rgba.resize(n_pixels * 4);
    for (size_t i = 0; i < n_pixels; i++) {
        for (int c = 0; c < 4; c++) {
            const float v = (pixels[c * n_pixels + i] + 1.0f) * 127.5f;
            if (!std::isfinite(v)) {
                LOG_ERR("%s: the decoded picture holds a value that is not a number\n", __func__);
                return false;
            }
            rgba[i * 4 + c] = (uint8_t) std::lround(std::min(std::max(v, 0.0f), 255.0f));
        }
    }
    return true;
}

void mtmd_gen_image_runner::hold(hold_level wanted) {
    held.reset(); // before the next one takes its place
    ggml_backend_dev_t dev = ggml_backend_get_device(backends.backend);
    const bool pooled = mtmd_pool_on(dev);
    for (level = wanted; level > HOLD_NONE; level = (hold_level) (level - 1)) {
        if (level == HOLD_WEIGHTS && !pooled) {
            continue; // they are on the card already
        }
        held = std::make_unique<mtmd_gen_image_held>();
        const int n_layer = model.hparams.n_layer;
        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (model.cbx_tensors.size() + 2 * n_layer * layouts.size()),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        held->ctx.reset(ggml_init(params));
        ggml_context * ctx = held->ctx.get();
        if (pooled) {
            for (const auto & [name, t] : model.cbx_tensors) {
                if (name.rfind("v.gen.dit.", 0) == 0) {
                    held->weights[name] = ggml_dup_tensor(ctx, t);
                    ggml_set_name(held->weights[name], name.c_str());
                }
            }
        }
        if (level == HOLD_ALL) {
            const int n_head = model.hparams.n_head;
            for (const auto * layout : layouts) {
                held->prefixes.emplace_back();
                auto & p = held->prefixes.back();
                for (int il = 0; il < n_layer; il++) {
                    p.k.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, model.hparams.n_embd / n_head, n_head, layout->n_prefix));
                    p.v.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, model.hparams.n_embd / n_head, n_head, layout->n_prefix));
                }
            }
        }
        if (pooled) {
            if (!held->hold.take(dev, ctx)) {
                held.reset();
                continue;
            }
            const int64_t t_start = ggml_time_ms();
            size_t n_bytes = 0;
            for (const auto & [name, t] : held->weights) {
                const ggml_tensor * src = model.cbx_tensors.at(name);
                GGML_ASSERT(ggml_backend_buffer_is_host(src->buffer)); // with a pool the weights wait in pinned memory
                ggml_backend_tensor_set(t, src->data, 0, ggml_nbytes(t));
                n_bytes += ggml_nbytes(t);
            }
            LOG_INF("%s: %.1f MiB of weights in the pool for all steps, copied in %d ms, %s the keys and values of the prompt\n", __func__,
                    n_bytes / 1048576.0, (int) (ggml_time_ms() - t_start), level == HOLD_ALL ? "with" : "without");
        } else {
            held->buf.reset(ggml_backend_alloc_ctx_tensors(ctx, backends.backend));
            if (!held->buf) {
                held.reset();
                continue;
            }
        }
        return;
    }
    if (pooled) {
        LOG_WRN("%s: SLOW: the pool has no room for the image model, its weights are copied for each step\n", __func__);
    }
}

void mtmd_gen_image_runner::begin_steps(const std::vector<const mtmd_gen_image_layout *> & layouts) {
    this->layouts = layouts;
    hold(HOLD_ALL);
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
        const size_t n = (size_t) (layout.n_tokens() - first) * mtmd_graph_qwen_image::n_channels; // the noisy picture is the last one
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
