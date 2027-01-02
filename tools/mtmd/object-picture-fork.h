#pragma once

// The picture that a 3D object is made from, as its encoder reads it: the object alone on black, in the middle of a square.

#include <algorithm>
#include <array>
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
        static constexpr double pi = 3.14159265358979323846; // not every compiler has a name for it
        auto sinc = [](double x) { return x == 0.0 ? 1.0 : std::sin(pi * x) / (pi * x); };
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

// how far each pixel is from the background: the largest step in colour that a way to it from the edge has to take. What a thing encloses is as far as the thing.
// The edge says what the background is: its middle colour and how it strays, much with light and shadow and little across. A step is counted in that measure, as log2(1 + step)
inline std::vector<float> object_from_edge(const unsigned char * rgba, int w, int h) {
    std::vector<size_t> edge;
    for (int i = 0; i < w; i++) { edge.push_back(i); edge.push_back((size_t) (h - 1) * w + i); }
    for (int i = 0; i < h; i++) { edge.push_back((size_t) i * w); edge.push_back((size_t) i * w + w - 1); }
    double middle[3];
    for (int c = 0; c < 3; c++) {
        std::nth_element(edge.begin(), edge.begin() + edge.size() / 2, edge.end(), [&](size_t a, size_t b) { return rgba[4 * a + c] < rgba[4 * b + c]; });
        middle[c] = rgba[4 * edge[edge.size() / 2] + c];
    }
    // the half that is closest to the middle: the thing may reach the edge
    auto apart = [&](size_t i) { double sum = 0.0; for (int c = 0; c < 3; c++) { sum += (rgba[4 * i + c] - middle[c]) * (rgba[4 * i + c] - middle[c]); } return sum; };
    std::nth_element(edge.begin(), edge.begin() + edge.size() / 2, edge.end(), [&](size_t a, size_t b) { return apart(a) < apart(b); });
    double m[3][3] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }; // one step of 8 bits is no difference
    const size_t n_half = edge.size() / 2 + 1;
    for (size_t k = 0; k < n_half; k++) {
        for (int a = 0; a < 3; a++) { for (int b = 0; b < 3; b++) { m[a][b] += (rgba[4 * edge[k] + a] - middle[a]) * (rgba[4 * edge[k] + b] - middle[b]) / n_half; } }
    }
    double inv[3][3];
    auto minor = [&](int a, int b) { return m[(a + 1) % 3][(b + 1) % 3] * m[(a + 2) % 3][(b + 2) % 3] - m[(a + 1) % 3][(b + 2) % 3] * m[(a + 2) % 3][(b + 1) % 3]; };
    const double det = m[0][0] * minor(0, 0) + m[0][1] * minor(0, 1) + m[0][2] * minor(0, 2);
    for (int a = 0; a < 3; a++) { for (int b = 0; b < 3; b++) { inv[a][b] = minor(b, a) / det; } }

    static constexpr int n_levels = 512; // of log2(1 + step): up to 8.8
    static constexpr float per_level = 9.0f / n_levels;
    const size_t n = (size_t) w * h;
    std::vector<int> own(n), reached(n, n_levels);
    for (size_t i = 0; i < n; i++) {
        double sum = 0.0;
        for (int a = 0; a < 3; a++) { for (int b = 0; b < 3; b++) { sum += (rgba[4 * i + a] - middle[a]) * inv[a][b] * (rgba[4 * i + b] - middle[b]); } }
        own[i] = std::min(n_levels - 1, (int) (std::log2(1.0 + std::sqrt(std::max(0.0, sum))) / per_level));
    }
    std::vector<std::vector<size_t>> next(n_levels);
    auto take = [&](size_t i, int from) {
        const int level = std::max(own[i], from);
        if (level < reached[i]) { reached[i] = level; next[level].push_back(i); }
    };
    for (size_t i : edge) { take(i, 0); }
    for (int level = 0; level < n_levels; level++) {
        while (!next[level].empty()) {
            const size_t i = next[level].back();
            next[level].pop_back();
            if (reached[i] < level) { continue; }
            if (i % w > 0)              { take(i - 1, level); }
            if (i % w + 1 < (size_t) w) { take(i + 1, level); }
            if (i >= (size_t) w)        { take(i - w, level); }
            if (i + w < n)              { take(i + w, level); }
        }
    }
    std::vector<float> res(n);
    for (size_t i = 0; i < n; i++) { res[i] = reached[i] * per_level; }
    return res;
}

// the value that parts them best into two groups (Otsu); all are one group when they are equal
inline float object_split(const std::vector<float> & x) {
    static constexpr int n_bins = 512;
    const float top = *std::max_element(x.begin(), x.end());
    if (top <= 0.0f) { return top; }
    std::vector<double> count(n_bins);
    double all = 0.0;
    for (float v : x) { const int b = std::min(n_bins - 1, (int) (v / top * n_bins)); count[b]++; all += b; }
    double n_low = 0.0, low = 0.0, best = -1.0;
    int first = 0, last = 0; // between two groups with nothing between them each value is as good: the middle
    for (int b = 0; b + 1 < n_bins; b++) {
        n_low += count[b]; low += b * count[b];
        const double n_high = x.size() - n_low;
        if (n_low == 0.0 || n_high == 0.0) { continue; }
        const double d = low / n_low - (all - low) / n_high, between = n_low * n_high * d * d;
        if (between > best * (1.0 + 1e-12)) { best = between; first = last = b; } else if (between >= best * (1.0 - 1e-12)) { last = b; }
    }
    return best < 0.0 ? top : ((first + last) / 2 + 1) * top / n_bins;
}

// 1 = the thing, 0 = background: what hangs together with the edge and looks like it. level: how far, as in object_from_edge(); below 0 = calculated from the picture
// shortcut: colour cannot tell a dark shadow from the thing; a network that cuts it out can
inline std::vector<float> object_mask_by_colour(const unsigned char * rgba, int w, int h, float level = -1.0f) {
    auto res = object_from_edge(rgba, w, h);
    const float limit = level >= 0.0f ? level : object_split(res);
    for (float & v : res) { v = v <= limit ? 0.0f : 1.0f; }
    return res;
}

// the thing, which is what is not transparent
inline object_square object_cut(const unsigned char * rgba, int w, int h) {
    const size_t n = (size_t) w * h;
    std::vector<float> x(n * 4);
    for (size_t i = 0; i < 4 * n; i++) { x[i] = rgba[i] / 255.0f; }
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

// the thing alone, n x n colours from its left to its right side and from its top down, for the look of an object that has no colours yet.
// What is not the thing takes the colour beside it: the outlines of the two are never quite the same
inline std::vector<float> object_front(const unsigned char * rgba, int w, int h, int n) {
    int left = w, top = h, right = -1, bottom = -1;
    for (int i = 0; i < w * h; i++) {
        if (rgba[4 * (size_t) i + 3] > 204) {
            left = std::min(left, i % w); right  = std::max(right,  i % w);
            top  = std::min(top,  i / w); bottom = std::max(bottom, i / w);
        }
    }
    if (right < 0) { return {}; }
    std::vector<float> res((size_t) n * n * 3, 0.0f);
    std::vector<char> known((size_t) n * n, 0);
    for (int i = 0; i < n * n; i++) {
        const int x = left + (i % n * 2 + 1) * (right - left + 1) / (2 * n), y = top + (i / n * 2 + 1) * (bottom - top + 1) / (2 * n);
        const unsigned char * p = &rgba[4 * ((size_t) y * w + x)];
        known[i] = p[3] > 204;
        for (int c = 0; known[i] && c < 3; c++) { res[3 * (size_t) i + c] = p[c] / 255.0f; }
    }
    for (int k = 0; k < n / 64; k++) { // the rim has some of the background in it
        const auto before = known;
        for (int i = 0; i < n * n; i++) {
            const int x = i % n, y = i / n;
            if (x == 0 || y == 0 || x == n - 1 || y == n - 1 || !before[i - 1] || !before[i + 1] || !before[i - n] || !before[i + n]) { known[i] = 0; }
        }
        if (std::find(known.begin(), known.end(), 1) == known.end()) { known = before; break; } // all of it is rim
    }
    for (bool more = true; more;) {
        more = false;
        const auto before = known;
        for (int i = 0; i < n * n; i++) {
            if (before[i]) { continue; }
            const int beside[4] = { i % n ? i - 1 : -1, i % n < n - 1 ? i + 1 : -1, i - n, i + n };
            for (int j : beside) {
                if (j < 0 || j >= n * n || !before[j]) { continue; }
                std::copy_n(&res[3 * (size_t) j], 3, &res[3 * (size_t) i]);
                known[i] = 1;
                more = true;
                break;
            }
        }
    }
    return res;
}

// the same as Idol reads it: with a border around the thing, and without the pixels at its rim, which have some of the background in them. margin: sides of the square in sides of the thing
inline object_square object_cut_wide(const unsigned char * rgba, int w, int h, int side, float margin) {
    std::vector<float> x((size_t) w * h * 4);
    for (size_t i = 0; i < x.size(); i++) { x[i] = rgba[i] / 255.0f; }
    const double scale = (double) side / std::min(w, h);
    const int sw = std::max(1, (int) std::lround(w * scale)), sh = std::max(1, (int) std::lround(h * scale));
    x = object_resize(x, w, h, 4, sw, sh);
    std::vector<float> alpha((size_t) sw * sh, 1.0f);
    int left = sw, top = sh, right = -1, bottom = -1;
    for (int i = 0; i < sw * sh; i++) {
        for (int py = std::max(0, i / sw - 1); py <= std::min(sh - 1, i / sw + 1); py++) {
            for (int px = std::max(0, i % sw - 1); px <= std::min(sw - 1, i % sw + 1); px++) { alpha[i] = std::min(alpha[i], x[4 * ((size_t) py * sw + px) + 3]); }
        }
        if (alpha[i] >= 0.5f / 255.0f) {
            left = std::min(left, i % sw); right  = std::max(right,  i % sw);
            top  = std::min(top,  i / sw); bottom = std::max(bottom, i / sw);
        }
    }
    object_square res;
    if (right < 0) { return res; }
    const double cx = (left + right) / 2.0, cy = (top + bottom) / 2.0, half = std::max({ right - left, bottom - top, 1 }) / 2.0 * margin;
    const int x0 = (int) (cx - half), y0 = (int) (cy - half);
    res.side = std::max(1, std::max((int) (cx + half) - x0, (int) (cy + half) - y0));
    res.rgb.assign((size_t) res.side * res.side * 3, 0.0f);
    for (size_t i = 0; i < res.rgb.size() / 3; i++) {
        const int px = x0 + (int) (i % res.side), py = y0 + (int) (i / res.side);
        if (px < 0 || py < 0 || px >= sw || py >= sh) { continue; }
        const size_t at = (size_t) py * sw + px;
        for (int c = 0; c < 3; c++) { res.rgb[3 * i + c] = x[4 * at + c] * alpha[at]; }
    }
    return res;
}

// the whole picture as a square, [3][side][side] in the measure of the networks that see
inline std::vector<float> object_seen(const unsigned char * rgba, int w, int h, int side) {
    static constexpr float mean[] = { 0.485f, 0.456f, 0.406f }, std[] = { 0.229f, 0.224f, 0.225f };
    std::vector<float> x((size_t) w * h * 3), res((size_t) side * side * 3);
    for (size_t i = 0; i < x.size(); i++) { x[i] = rgba[i / 3 * 4 + i % 3] / 255.0f; }
    x = object_resize(x, w, h, 3, side, side);
    for (size_t i = 0; i < res.size(); i++) { const size_t c = i / ((size_t) side * side), p = i % ((size_t) side * side); res[i] = (x[3 * p + c] - mean[c]) / std[c]; }
    return res;
}

// what is not transparent at all, over grey of the strength `behind`, in the middle of a square whose rest is `beside`
inline object_square object_cut_tight(const unsigned char * rgba, int w, int h, float behind, float beside) {
    int left = w, top = h, right = -1, bottom = -1;
    for (int i = 0; i < w * h; i++) {
        if (rgba[4 * (size_t) i + 3] == 0) { continue; }
        left = std::min(left, i % w); right  = std::max(right,  i % w);
        top  = std::min(top,  i / w); bottom = std::max(bottom, i / w);
    }
    object_square res;
    if (right < 0) { return res; }
    const int cw = right - left + 1, ch = bottom - top + 1;
    res.side = std::max(cw, ch);
    res.rgb.assign((size_t) res.side * res.side * 3, beside);
    for (int y = 0; y < ch; y++) {
        for (int x = 0; x < cw; x++) {
            const unsigned char * p = &rgba[4 * ((size_t) (top + y) * w + left + x)];
            const float a = p[3] / 255.0f;
            for (int c = 0; c < 3; c++) { res.rgb[3 * ((size_t) (y + (res.side - ch) / 2) * res.side + x + (res.side - cw) / 2) + c] = a * p[c] / 255.0f + (1.0f - a) * behind; }
        }
    }
    return res;
}

// the same as FLiTo reads it: the middle of the picture stays the middle, so the direction of the view does. Red, green, blue and alpha of each pixel. fill: sides of the thing in sides of the square
inline object_square object_cut_centred(const unsigned char * rgba, int w, int h, float fill) {
    int left = w, top = h, right = -1, bottom = -1;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if (rgba[4 * ((size_t) y * w + x) + 3] <= 0.8f * 255.0f) { continue; }
            left = std::min(left, x); right  = std::max(right,  x);
            top  = std::min(top,  y); bottom = std::max(bottom, y);
        }
    }
    object_square res;
    if (right < 0) { return res; }
    const double cx = w / 2.0, cy = h / 2.0, side = 2.0 * std::max({ std::fabs(right - cx), std::fabs(left - cx), std::fabs(bottom - cy), std::fabs(top - cy), 0.5 });
    res.side = std::max(1, (int) (side / fill));
    const int x0 = (int) (cx - res.side / 2.0), y0 = (int) (cy - res.side / 2.0);
    res.rgb.assign((size_t) res.side * res.side * 4, 0.0f);
    for (int y = std::max(0, -y0); y < res.side && y0 + y < h; y++) {
        for (int x = std::max(0, -x0); x < res.side && x0 + x < w; x++) {
            const unsigned char * p = &rgba[4 * ((size_t) (y0 + y) * w + x0 + x)];
            float * to = &res.rgb[4 * ((size_t) y * res.side + x)];
            to[3] = p[3] / 255.0f;
            for (int c = 0; c < 3; c++) { to[c] = p[c] / 255.0f * to[3]; }
        }
    }
    return res;
}

// the thing as large as in one of the views of its mesh, that whose box (width, height) has the sides most like its own, in the middle of a square. Red, green, blue and alpha from 0 to 1, empty: there is nothing
inline std::vector<float> object_cut_like(const unsigned char * rgba, int w, int h, const std::vector<std::array<int, 2>> & boxes, int side) {
    int left = w, top = h, right = -1, bottom = -1;
    for (int i = 0; i < w * h; i++) {
        if (rgba[4 * (size_t) i + 3] == 0) { continue; }
        left = std::min(left, i % w); right  = std::max(right,  i % w);
        top  = std::min(top,  i / w); bottom = std::max(bottom, i / w);
    }
    if (right < 0 || boxes.empty()) { return {}; }
    const int cw = right + 1 - left, ch = bottom + 1 - top;
    std::vector<float> cut(4 * (size_t) cw * ch);
    for (size_t i = 0; i < cut.size(); i++) {
        const unsigned char * p = &rgba[4 * ((top + i / 4 / cw) * (size_t) w + left + i / 4 % cw)];
        cut[i] = i % 4 == 3 ? p[3] / 255.0f : p[i % 4] / 255.0f * p[3] / 255.0f;
    }
    auto apart = [&](const std::array<int, 2> & b) { return std::fabs((float) b[0] / std::max(b[1], 1) - (float) cw / ch); };
    const auto & box = *std::min_element(boxes.begin(), boxes.end(), [&](const auto & a, const auto & b) { return apart(a) < apart(b); });
    const float by_w = (box[0] - 1) * 1.1f / cw, by_h = (box[1] - 1) * 1.1f / ch; // the publisher's rule: a border of a tenth, the larger change counts
    const float scale = std::min({ std::fabs(1.0f - by_w) > std::fabs(1.0f - by_h) ? by_w : by_h, (float) side / cw, (float) side / ch });
    const int tw = std::clamp((int) (cw * scale), 1, side), th = std::clamp((int) (ch * scale), 1, side);
    const auto small_one = object_resize(cut, cw, ch, 4, tw, th);
    std::vector<float> res(4 * (size_t) side * side, 0.0f);
    for (int y = 0; y < th; y++) { for (int x = 0; x < tw; x++) {
        const float * p = &small_one[4 * ((size_t) y * tw + x)];
        float * to = &res[4 * (((side - th) / 2 + y) * (size_t) side + (side - tw) / 2 + x)];
        to[3] = std::clamp(p[3], 0.0f, 1.0f);
        for (int c = 0; c < 3 && to[3] > 0.0f; c++) { to[c] = std::clamp(p[c] / to[3], 0.0f, 1.0f); }
    } }
    return res;
}

// the square in the middle of a larger one, `fill` of whose side it takes. The rest is `beside`
inline object_square object_widen(const object_square & cut, float fill, float beside) {
    object_square res;
    res.side = std::max(cut.side, (int) std::lround(cut.side / fill));
    res.rgb.assign((size_t) res.side * res.side * 3, beside);
    const int from = (res.side - cut.side) / 2;
    for (int y = 0; y < cut.side; y++) { std::copy_n(&cut.rgb[3 * (size_t) y * cut.side], 3 * (size_t) cut.side, &res.rgb[3 * ((size_t) (from + y) * res.side + from)]); }
    return res;
}

// for each patch, if there is any of the thing in it. cut: how much of it there is in a pixel, 0 to 1
inline std::vector<uint8_t> object_shown(const object_square & cut, int side, int p = 16) {
    const auto x = object_resize(cut.rgb, cut.side, cut.side, 3, side, side);
    std::vector<uint8_t> res((size_t) (side / p) * (side / p), 0);
    for (int y = 0; y < side; y++) { for (int i = 0; i < side; i++) { if (x[3 * ((size_t) y * side + i)] >= 1.0f / 255.0f) { res[(size_t) (y / p) * (side / p) + i / p] = 1; } } }
    return res;
}

// [(side / p)^2][n_values][p][p], as the kernel of the first layer lies. n_values: of a pixel, the fourth stays as it is
inline std::vector<float> object_patches(const object_square & cut, int side, int p = 16, int n_values = 3) {
    static constexpr float mean[] = { 0.485f, 0.456f, 0.406f }, std[] = { 0.229f, 0.224f, 0.225f };
    const auto x = object_resize(cut.rgb, cut.side, cut.side, n_values, side, side);
    std::vector<float> res;
    res.reserve(x.size());
    for (int i = 0; i < side / p * (side / p); i++) {
        const int top = i / (side / p) * p, left = i % (side / p) * p;
        for (int c = 0; c < n_values; c++) {
            for (int k = 0; k < p * p; k++) {
                const float v = x[n_values * ((size_t) (top + k / p) * side + left + k % p) + c];
                res.push_back(c < 3 ? (v - mean[c]) / std[c] : v);
            }
        }
    }
    return res;
}
