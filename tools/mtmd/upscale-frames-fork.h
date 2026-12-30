#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// The pictures on both sides of the upscaler, as values [width, height, colors] from -1 to 1.

inline int upscale_padded(int size, int scale) { // the networks take sides that are a multiple of 32 pixels in the large picture
    const int multiple = 32 / scale;
    return (size + multiple - 1) / multiple * multiple;
}

// rgba: width * height * 4 bytes; behind its edges the last pixel goes on
inline std::vector<float> upscale_input(const uint8_t * rgba, int width, int height, int scale) {
    const int w = upscale_padded(width, scale), h = upscale_padded(height, scale);
    std::vector<float> res((size_t) w * h * 3);
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                res[((size_t) c * h + y) * w + x] = rgba[((size_t) std::min(y, height - 1) * width + std::min(x, width - 1)) * 4 + c] / 127.5f - 1.0f;
            }
        }
    }
    return res;
}

struct upscale_reach { int first; std::vector<float> weights; }; // what a pixel of the large picture takes from the small one, along one side

// cubic: over four pixels, else over two; a pixel outside counts as the one at the edge
inline std::vector<upscale_reach> upscale_reaches(int size, int scale, bool cubic) {
    const double a = -0.75;
    auto weight = [&](double d) {
        d = std::fabs(d);
        return !cubic ? std::max(0.0, 1.0 - d) : d <= 1.0 ? ((a + 2.0) * d - (a + 3.0)) * d * d + 1.0 : d < 2.0 ? (((d - 5.0) * d + 8.0) * d - 4.0) * a : 0.0;
    };
    std::vector<upscale_reach> res(size * scale);
    for (int i = 0; i < size * scale; i++) {
        const double at = (i + 0.5) / scale - 0.5;
        const int from = (int) std::floor(at) - (cubic ? 1 : 0), n = cubic ? 4 : 2;
        auto & r = res[i];
        r.first = std::clamp(from, 0, size - 1);
        r.weights.assign(std::clamp(from + n - 1, 0, size - 1) - r.first + 1, 0.0f);
        for (int k = from; k < from + n; k++) {
            r.weights[std::clamp(k, 0, size - 1) - r.first] += (float) weight(at - k);
        }
    }
    return res;
}

inline std::vector<float> upscale_plain(const std::vector<float> & in, int w, int h, int scale, bool cubic) {
    const auto xs = upscale_reaches(w, scale, cubic), ys = upscale_reaches(h, scale, cubic);
    const int W = w * scale, H = h * scale;
    std::vector<float> rows((size_t) W * h * 3), res((size_t) W * H * 3);
    for (int y = 0; y < 3 * h; y++) {
        for (int x = 0; x < W; x++) {
            float sum = 0.0f;
            for (size_t k = 0; k < xs[x].weights.size(); k++) {
                sum += xs[x].weights[k] * in[(size_t) y * w + xs[x].first + k];
            }
            rows[(size_t) y * W + x] = sum;
        }
    }
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < H; y++) {
            float * to = res.data() + ((size_t) c * H + y) * W;
            for (size_t k = 0; k < ys[y].weights.size(); k++) {
                const float * from = rows.data() + ((size_t) c * h + ys[y].first + k) * W;
                for (int x = 0; x < W; x++) {
                    to[x] += ys[y].weights[k] * from[x];
                }
            }
        }
    }
    return res;
}

// what the network reads of the small picture: squares of 4 * scale pixels as the values of a cell, [cells x, cells y, values]
inline std::vector<float> upscale_squares(const std::vector<float> & in, int w, int h, int scale) {
    const int p = 4 * scale;
    const auto large = scale == 4 ? upscale_plain(in, w, h, 4, false) : in;
    if (scale == 4) { w *= 4; h *= 4; }
    const int cw = w / p, ch = h / p;
    std::vector<float> res(large.size());
    for (size_t i = 0; i < large.size(); i++) {
        const int x = (int) (i % w), y = (int) (i / w % h), c = (int) (i / w / h);
        res[((size_t) ((c * p + y % p) * p + x % p) * ch + y / p) * cw + x / p] = large[i];
    }
    return res;
}

// values of a latent [width, height, 48 values] as tokens of 2 x 2 cells and back: column of the square before its row, the 48 values together
inline std::vector<float> upscale_tokens(const std::vector<float> & x, int w, int h, int n_values, bool back) {
    std::vector<float> res(x.size());
    for (int y = 0; y < h; y++) {
        for (int c = 0; c < w; c++) {
            const size_t token = ((size_t) (y / 2) * (w / 2) + c / 2) * 4 + (y % 2) * 2 + c % 2;
            for (int v = 0; v < n_values; v++) {
                const size_t cell = ((size_t) v * h + y) * w + c;
                back ? res[cell] = x[token * n_values + v] : res[token * n_values + v] = x[cell];
            }
        }
    }
    return res;
}

// more: [768, cells], the values of 16 x 16 pixels. The enlarged frame with them, cut to its size
inline void upscale_output(const std::vector<float> & in, const std::vector<float> & more, int width, int height, int scale, uint8_t * rgba) {
    const int w = upscale_padded(width, scale), h = upscale_padded(height, scale), W = w * scale, H = h * scale;
    const auto plain = upscale_plain(in, w, h, scale, true);
    for (int y = 0; y < height * scale; y++) {
        for (int x = 0; x < width * scale; x++) {
            uint8_t * to = rgba + ((size_t) y * width * scale + x) * 4;
            for (int c = 0; c < 3; c++) {
                const float v = plain[((size_t) c * H + y) * W + x] + more[((size_t) (y / 16) * (W / 16) + x / 16) * 768 + (c * 16 + y % 16) * 16 + x % 16];
                to[c] = (uint8_t) std::clamp((v + 1.0f) * 127.5f, 0.0f, 255.0f);
            }
            to[3] = 255;
        }
    }
}

// a clip goes in runs of 16 frames, the last frame of one is the first one of the next: {first frame, frames}
inline std::vector<std::pair<int, int>> upscale_runs(int n_frames) {
    std::vector<std::pair<int, int>> res;
    for (int from = 0; from == 0 || from < n_frames - 1; from += 15) {
        res.push_back({ from, std::min(16, n_frames - from) });
    }
    return res;
}
