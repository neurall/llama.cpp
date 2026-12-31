#pragma once

// The picture that a 3D object is made from, as its encoder reads it: the object alone on black, in the middle of a square.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

struct object_square {
    int side = 0; // 0: the picture is empty
    std::vector<float> rgb; // [side][side][3], 0 to 1
};

// smaller or larger: each side with a Lanczos window that reads all pixels under it
inline std::vector<float> object_resize(const std::vector<float> & in, int w, int h, int n_values, int to_w, int to_h) {
    auto along = [&](const std::vector<float> & x, int n, int to, int n_rows, bool rows) { // the side n becomes to
        std::vector<float> res((size_t) to * n_rows * n_values, 0.0f);
        const double scale = (double) n / to, wide = std::max(scale, 1.0), reach = 3.0 * wide;
        auto sinc = [](double x) { return x == 0.0 ? 1.0 : std::sin(M_PI * x) / (M_PI * x); };
        for (int i = 0; i < to; i++) {
            const double middle = (i + 0.5) * scale;
            const int from = std::max(0, (int) (middle - reach + 0.5)), end = std::min(n, (int) (middle + reach + 0.5));
            std::vector<double> part;
            double sum = 0.0;
            for (int j = from; j < end; j++) {
                const double d = (j + 0.5 - middle) / wide;
                part.push_back(std::fabs(d) < 3.0 ? sinc(d) * sinc(d / 3.0) : 0.0);
                sum += part.back();
            }
            for (int r = 0; r < n_rows; r++) {
                for (int v = 0; v < n_values; v++) {
                    double y = 0.0;
                    for (int j = from; j < end; j++) { y += part[j - from] * x[(rows ? (size_t) j * n_rows + r : (size_t) r * n + j) * n_values + v]; }
                    res[(rows ? (size_t) i * n_rows + r : (size_t) r * to + i) * n_values + v] = (float) std::clamp(y / sum, 0.0, 1.0);
                }
            }
        }
        return res;
    };
    if (w == to_w && h == to_h) { return in; }
    return along(along(in, w, to_w, h, false), h, to_h, to_w, true);
}

inline object_square object_cut(const unsigned char * rgba, int w, int h) {
    const size_t n = (size_t) w * h;
    std::vector<float> x(n * 4);
    bool solid = true;
    for (size_t i = 0; i < 4 * n; i++) {
        x[i]  = rgba[i] / 255.0f;
        solid = solid && (i % 4 != 3 || rgba[i] == 255);
    }
    if (solid) { // shortcut: what has the colour of the edge and hangs together with it is background. A picture with a real scene behind the object needs a model that cuts it out
        std::vector<int> edge[3];
        auto each_edge = [&](auto && f) {
            for (int i = 0; i < w; i++) { f((size_t) i); f((size_t) (h - 1) * w + i); }
            for (int i = 0; i < h; i++) { f((size_t) i * w); f((size_t) i * w + w - 1); }
        };
        each_edge([&](size_t i) { for (int c = 0; c < 3; c++) { edge[c].push_back(rgba[4 * i + c]); } });
        int middle[3];
        for (int c = 0; c < 3; c++) {
            std::nth_element(edge[c].begin(), edge[c].begin() + edge[c].size() / 2, edge[c].end());
            middle[c] = edge[c][edge[c].size() / 2];
        }
        // a coloured background is followed through its shades and shadows: what has its hue, and enough of it. Grey has no hue, there only the distance counts
        const float grey = (middle[0] + middle[1] + middle[2]) / 3.0f;
        float strength = 0.0f; // squared
        for (int c = 0; c < 3; c++) { strength += (middle[c] - grey) * (middle[c] - grey); }
        auto same_hue = [&](const unsigned char * p) {
            if (strength < 40 * 40) { return false; } // suspect: below it noise makes the hue
            const float g = (p[0] + p[1] + p[2]) / 3.0f;
            float along = 0.0f, all = 0.0f;
            for (int c = 0; c < 3; c++) { along += (p[c] - g) * (middle[c] - grey); all += (p[c] - g) * (p[c] - g); }
            return along >= 0.4f * strength && along >= 0.9f * std::sqrt(all * strength); // suspect: a shadow of 0.4 of the light, 26 degrees of hue
        };
        std::vector<size_t> next;
        auto take = [&](size_t i) {
            bool close = true;
            for (int c = 0; c < 3; c++) { close = close && std::abs(rgba[4 * i + c] - middle[c]) <= 24; } // suspect: how far a plain background strays, for its shadows and for JPEG
            if (!close && !same_hue(rgba + 4 * i)) { return; }
            if (x[4 * i + 3] != 0.0f) { x[4 * i + 3] = 0.0f; next.push_back(i); }
        };
        each_edge(take);
        while (!next.empty()) {
            const size_t i = next.back();
            next.pop_back();
            if (i % w > 0)               { take(i - 1); }
            if (i % w + 1 < (size_t) w)  { take(i + 1); }
            if (i >= (size_t) w)         { take(i - w); }
            if (i + w < n)               { take(i + w); }
        }
    }
    const double scale = std::min(1.0, 1024.0 / std::max(w, h));
    const int sw = std::max(1, (int) (w * scale)), sh = std::max(1, (int) (h * scale));
    x = object_resize(x, w, h, 4, sw, sh);
    int left = sw, top = sh, right = -1, bottom = -1;
    for (int i = 0; i < sw * sh; i++) {
        if (x[4 * i + 3] > 0.8f) {
            left = std::min(left, i % sw); right  = std::max(right,  i % sw);
            top  = std::min(top,  i / sw); bottom = std::max(bottom, i / sw);
        }
    }
    object_square res;
    if (right < 0) { return res; }
    res.side = std::max({ right - left, bottom - top, 1 });
    res.rgb.assign((size_t) res.side * res.side * 3, 0.0f);
    const int x0 = (left + right) / 2 - res.side / 2, y0 = (top + bottom) / 2 - res.side / 2;
    for (int i = 0; i < res.side * res.side; i++) {
        const int px = x0 + i % res.side, py = y0 + i / res.side;
        if (px < 0 || py < 0 || px >= sw || py >= sh) { continue; }
        const float * p = &x[4 * ((size_t) py * sw + px)];
        for (int c = 0; c < 3; c++) { res.rgb[3 * (size_t) i + c] = p[c] * p[3]; }
    }
    return res;
}

// [(side / 16)^2][3][16][16], as the kernel of the first layer lies
inline std::vector<float> object_patches(const object_square & cut, int side) {
    static constexpr float mean[] = { 0.485f, 0.456f, 0.406f }, std[] = { 0.229f, 0.224f, 0.225f };
    static constexpr int p = 16;
    const auto x = object_resize(cut.rgb, cut.side, cut.side, 3, side, side);
    std::vector<float> res;
    res.reserve(x.size());
    for (int i = 0; i < side / p * (side / p); i++) {
        const int top = i / (side / p) * p, left = i % (side / p) * p;
        for (int c = 0; c < 3; c++) {
            for (int k = 0; k < p * p; k++) { res.push_back((x[3 * ((size_t) (top + k / p) * side + left + k % p) + c] - mean[c]) / std[c]); }
        }
    }
    return res;
}
