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

bool mtmd_gen_image_runner::compute(const std::function<ggml_cgraph * ()> & build, const inputs & inp, std::vector<float> & out) {
    ggml_backend_sched_t sched = backends.sched.get();
    ggml_backend_sched_reset(sched);
    mtmd_pool_lease lease;
    ggml_cgraph * gf = backends.alloc_graph(build, lease);
    if (!gf) {
        LOG_ERR("%s: failed to allocate compute graph\n", __func__);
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
        g = std::make_unique<mtmd_graph_qwen_image>(model);
        return g->build_encode(width, height);
    }, { { "inp_pixels", bytes_of(pixels) } }, latent);
}

bool mtmd_gen_image_runner::decode(const std::vector<float> & latent, int width, int height, std::vector<uint8_t> & rgba) {
    std::unique_ptr<mtmd_graph_qwen_image> g;
    std::vector<float> pixels;
    if (!compute([&]() {
            g = std::make_unique<mtmd_graph_qwen_image>(model);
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

bool mtmd_gen_image_runner::velocity(const mtmd_gen_image_layout & layout, const std::vector<float> & latent, const float * text, int n_text, float time, std::vector<float> & out) {
    const float times[2] = { time * 1000.0f, 0.0f }; // the prefix is always seen as free of noise
    inputs inp = {
        { "inp_latent", bytes_of(latent) },
        { "inp_text",   { text, sizeof(float) * n_text * model.hparams.projection_dim } },
        { "inp_time",   { times, sizeof(times) } },
        { "inp_pos_0",  bytes_of(layout.pos[0]) },
        { "inp_pos_1",  bytes_of(layout.pos[1]) },
        { "inp_pos_2",  bytes_of(layout.pos[2]) },
    };
    std::vector<std::vector<ggml_fp16_t>> masks;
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
    std::unique_ptr<mtmd_graph_qwen_image> g;
    return compute([&]() {
        g = std::make_unique<mtmd_graph_qwen_image>(model);
        return g->build_velocity(layout, n_text);
    }, inp, out);
}
