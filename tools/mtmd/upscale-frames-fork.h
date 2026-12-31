#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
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

// to any size, over four pixels, or over four pixels of the smaller picture when it gets smaller
inline std::vector<upscale_reach> upscale_reaches_to(int size, int to) {
    const double a = -0.75, step = (double) size / to, wide = std::max(1.0, step);
    std::vector<upscale_reach> res(to);
    for (int i = 0; i < to; i++) {
        const double at = (i + 0.5) * step - 0.5;
        const int from = (int) std::floor(at - 2.0 * wide) + 1, end = (int) std::ceil(at + 2.0 * wide); // behind the last one
        auto & r = res[i];
        r.first = std::clamp(from, 0, size - 1);
        r.weights.assign(std::clamp(end - 1, 0, size - 1) - r.first + 1, 0.0f);
        double sum = 0.0;
        std::vector<double> parts;
        for (int k = from; k < end; k++) {
            const double d = std::fabs(at - k) / wide;
            parts.push_back(d <= 1.0 ? ((a + 2.0) * d - (a + 3.0)) * d * d + 1.0 : d < 2.0 ? (((d - 5.0) * d + 8.0) * d - 4.0) * a : 0.0);
            sum += parts.back();
        }
        for (int k = from; k < end; k++) { r.weights[std::clamp(k, 0, size - 1) - r.first] += (float) (parts[k - from] / sum); }
    }
    return res;
}

inline std::vector<float> upscale_by(const std::vector<float> & in, int w, int h, const std::vector<upscale_reach> & xs, const std::vector<upscale_reach> & ys) {
    const int W = (int) xs.size(), H = (int) ys.size();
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

inline std::vector<float> upscale_plain(const std::vector<float> & in, int w, int h, int scale, bool cubic) {
    return upscale_by(in, w, h, upscale_reaches(w, scale, cubic), upscale_reaches(h, scale, cubic));
}
inline std::vector<float> upscale_to_size(const std::vector<float> & in, int w, int h, int W, int H) {
    return upscale_by(in, w, h, upscale_reaches_to(w, W), upscale_reaches_to(h, H));
}

// what is wider than 32 pixels: five times a blur over 3 pixels that lie 1, 2, 4, 8 and 16 apart
inline std::vector<float> upscale_broad(std::vector<float> in, int w, int h) {
    std::vector<float> out(in.size());
    for (int apart = 1; apart <= 16; apart *= 2) {
        for (const bool down : { false, true }) {
            for (size_t c = 0; c < in.size() / ((size_t) w * h); c++) {
                const float * from = in.data() + c * w * h;
                float *       to   = out.data() + c * w * h;
                for (int y = 0; y < h; y++) {
                    const float * row = from + (size_t) y * w, * above = from + (size_t) std::max(0, y - apart) * w, * below = from + (size_t) std::min(h - 1, y + apart) * w;
                    for (int x = 0; x < w; x++) {
                        to[(size_t) y * w + x] = 0.5f * row[x] + 0.25f * (down ? above[x] + below[x] : row[std::max(0, x - apart)] + row[std::min(w - 1, x + apart)]);
                    }
                }
            }
            in.swap(out);
        }
    }
    return in;
}

// a drawn picture gets the broad colours of the one that it was drawn from
inline void upscale_recolour(std::vector<float> & drawn, const std::vector<float> & like, int w, int h) {
    const auto off = upscale_broad(drawn, w, h), right = upscale_broad(like, w, h);
    for (size_t i = 0; i < drawn.size(); i++) { drawn[i] += right[i] - off[i]; }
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

//
// a model that makes tiles of a fixed size: each side of them is `side` pixels of the small picture, a quarter of it lies in the next one
//

inline std::vector<int> upscale_tile_places(int length, int side) {
    std::vector<int> res = { 0 };
    while (res.back() + side < length) {
        res.push_back(std::min(res.back() + side * 3 / 4, length - side));
    }
    return res;
}

// what each tile gives to the pixels along one side of the large picture: it fades to its edges, not at those of the picture. All of a pixel make 1
inline std::vector<std::vector<float>> upscale_tile_shares(const std::vector<int> & places, int side, int scale) {
    const int n = side * scale;
    std::vector<std::vector<float>> res(places.size(), std::vector<float>(n));
    std::vector<float> sum((places.back() + side) * scale, 0.0f);
    for (int pass = 0; pass < 2; pass++) {
        for (size_t i = 0; i < places.size(); i++) {
            for (int x = 0; x < n; x++) {
                float & s = res[i][x], & all = sum[places[i] * scale + x];
                if (pass == 1) {
                    s /= all;
                    continue;
                }
                const bool edge = (i == 0 && x < n / 2) || (i + 1 == places.size() && x >= n / 2);
                s = edge ? 1.0f : (float) (0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * x / n));
                all += s;
            }
        }
    }
    return res;
}

// the tile from x0, y0 on in the size of the large picture, values from -1 to 1; behind the edges of the picture the last pixel goes on
inline std::vector<float> upscale_tile_of(const uint8_t * rgba, int width, int height, int x0, int y0, int side, int scale) {
    std::vector<float> in((size_t) side * side * 3);
    for (size_t i = 0; i < in.size(); i++) {
        const int x = (int) (i % side), y = (int) (i / side % side), c = (int) (i / side / side);
        in[i] = rgba[((size_t) std::min(y0 + y, height - 1) * width + std::min(x0 + x, width - 1)) * 4 + c] / 127.5f - 1.0f;
    }
    auto res = upscale_plain(in, side, side, scale, true);
    for (float & v : res) { v = std::clamp(v, -1.0f, 1.0f); }
    return res;
}

// a tile [w, h, 3] of a picture as it is, values from 0 to 1. Beyond its edges the picture is mirrored
inline std::vector<float> upscale_tile_plain(const uint8_t * rgba, int width, int height, int x0, int y0, int w, int h) {
    auto mirrored = [](int i, int n) { const int k = n > 1 ? i % (2 * n - 2) : 0; return k < n ? k : 2 * n - 2 - k; };
    std::vector<float> res((size_t) w * h * 3);
    for (size_t i = 0; i < res.size(); i++) {
        const int x = x0 + (int) (i % w), y = y0 + (int) (i / w % h), c = (int) (i / w / h);
        res[i] = rgba[((size_t) mirrored(y, height) * width + mirrored(x, width)) * 4 + c] / 255.0f;
    }
    return res;
}

// SeedVR2: the windows of a clip of w x h x t tokens, in which each cell sees the others and the text. The clip counts as one of 80 x 45 tokens with three windows along each side, larger ones
// have more of them. moved: by half a window, where there is more than one
struct restore_windows {
    std::vector<int32_t> order, back, pos[3];     // the cells window by window, where each cell went, and the frame (behind the text), row and column of each within its window
    std::vector<std::pair<int, int>> groups;      // {cells of a window, windows}: those of one size follow each other
};
inline restore_windows restore_windows_of(int w, int h, int t, int n_text, bool moved) {
    const double scale = std::sqrt(80.0 * 45.0 / ((double) w * h));
    struct side { int window; double shift; int n; };
    auto cut = [&](int length, int window) {
        const double shift = moved && window < length ? 0.5 : 0.0;
        return side{ window, shift, shift > 0.0 ? (int) std::ceil((length - shift) / window) + 1 : (length + window - 1) / window };
    };
    auto third = [&](int length) { return (int) std::ceil(std::nearbyint(length * scale) / 3.0); };
    const side x = cut(w, third(w)), y = cut(h, third(h)), z = cut(t, (std::min(t, 30) + 3) / 4);
    auto range = [](const side & s, int i, int length) { return std::make_pair(std::max(0, (int) ((i - s.shift) * s.window)), std::min(length, (int) ((i - s.shift + 1.0) * s.window))); };
    std::map<int, std::vector<std::array<int, 6>>> by_size;
    for (int ix = 0; ix < x.n; ix++) {
        for (int iy = 0; iy < y.n; iy++) {
            for (int iz = 0; iz < z.n; iz++) {
                const auto [x0, x1] = range(x, ix, w); const auto [y0, y1] = range(y, iy, h); const auto [z0, z1] = range(z, iz, t);
                if (x1 > x0 && y1 > y0 && z1 > z0) { by_size[(x1 - x0) * (y1 - y0) * (z1 - z0)].push_back({ x0, x1, y0, y1, z0, z1 }); }
            }
        }
    }
    restore_windows res;
    res.back.assign((size_t) w * h * t, -1);
    for (const auto & [n, windows] : by_size) {
        res.groups.push_back({ n, (int) windows.size() });
        for (const auto & b : windows) {
            for (int f = b[4]; f < b[5]; f++) {
                for (int r = b[2]; r < b[3]; r++) {
                    for (int c = b[0]; c < b[1]; c++) {
                        const int cell = (f * h + r) * w + c;
                        res.back[cell] = (int32_t) res.order.size();
                        res.order.push_back(cell);
                        res.pos[0].push_back(n_text + f - b[4]);
                        res.pos[1].push_back(r - b[2]);
                        res.pos[2].push_back(c - b[0]);
                    }
                }
            }
        }
    }
    return res;
}

// adds a tile [n, m, 3] of values from -1 to 1 to the large picture [W, H, 3] of values from 0 to 1. false: one is no number
inline bool upscale_tile_add(std::vector<float> & large, size_t W, size_t H, const float * tile, size_t x0, size_t y0, const std::vector<float> & share_x, const std::vector<float> & share_y) {
    const size_t n = share_x.size(), m = share_y.size();
    for (size_t c = 0; c < 3; c++) {
        for (size_t y = 0; y < m && y0 + y < H; y++) {
            for (size_t x = 0; x < n && x0 + x < W; x++) {
                const float v = tile[(c * m + y) * n + x];
                if (!std::isfinite(v)) { return false; }
                large[(c * H + y0 + y) * W + x0 + x] += std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f) * share_x[x] * share_y[y];
            }
        }
    }
    return true;
}

// Kandinsky ImageSR: the noise level for how much is drawn anew, 0 to 1 in the nine steps that were published
inline float upscale_level(int scale, float change) {
    static constexpr float levels[2][9] = { { 0.07f, 0.086f, 0.118f, 0.134f, 0.15f, 0.18f, 0.21f, 0.27f, 0.30f }, { 0.17f, 0.1885f, 0.207f, 0.2255f, 0.244f, 0.278f, 0.312f, 0.346f, 0.38f } };
    return levels[scale == 4][(int) std::lround(std::clamp(change, 0.0f, 1.0f) * 8.0f)];
}

// a clip goes in runs of 16 frames, the last frame of one is the first one of the next: {first frame, frames}
inline std::vector<std::pair<int, int>> upscale_runs(int n_frames) {
    std::vector<std::pair<int, int>> res;
    for (int from = 0; from == 0 || from < n_frames - 1; from += 15) {
        res.push_back({ from, std::min(16, n_frames - from) });
    }
    return res;
}
