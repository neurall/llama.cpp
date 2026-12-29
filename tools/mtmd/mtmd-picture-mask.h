#pragma once
// fork: which part of a picture is drawn anew. A mask has a byte for each pixel, not 0 = anew

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using picture_mask = std::vector<uint8_t>;

// "440,60,780,400": left, top, right, bottom in pixels of the result, "40%,5%,75%,40%" as shares. Empty: it is no box
inline picture_mask picture_mask_box(const std::string & spec, int w, int h) {
    double v[4];
    int used = 0;
    const char * s = spec.c_str();
    for (int i = 0; i < 4; i++) {
        if (std::sscanf(s, "%lf%n", &v[i], &used) != 1 || !(v[i] >= 0 && v[i] <= 1e6)) { return {}; }
        s += used;
        if (*s == '%') { v[i] *= (i % 2 ? h : w) / 100.0; s++; }
        if (*s != (i < 3 ? ',' : '\0')) { return {}; }
        s++;
    }
    const int x0 = std::min<int>(w, (int) v[0]), y0 = std::min<int>(h, (int) v[1]), x1 = std::min<int>(w, (int) std::ceil(v[2])), y1 = std::min<int>(h, (int) std::ceil(v[3]));
    if (x1 <= x0 || y1 <= y0) { return {}; }
    picture_mask res((size_t) w * h, 0);
    for (int y = y0; y < y1; y++) { std::fill(&res[(size_t) y * w + x0], &res[(size_t) y * w + x0] + (x1 - x0), 255); }
    return res;
}

// distance of each pixel to the nearest one of the mask, in pixels
inline std::vector<float> picture_mask_distance(const picture_mask & mask, int w, int h) {
    std::vector<float> d(mask.size());
    for (size_t i = 0; i < d.size(); i++) { d[i] = mask[i] ? 0.0f : 1e9f; }
    const float diagonal = std::sqrt(2.0f);
    const auto nearer = [&](int x, int y, int dx, int dy) {
        const int a = x + dx, b = y + dy;
        if (a >= 0 && a < w && b >= 0 && b < h) { float & to = d[(size_t) y * w + x]; to = std::min(to, d[(size_t) b * w + a] + (dx && dy ? diagonal : 1.0f)); }
    };
    for (int y = 0; y < h; y++)      { for (int x = 0; x < w; x++)      { nearer(x, y, -1, 0); nearer(x, y, -1, -1); nearer(x, y, 0, -1); nearer(x, y, 1, -1); } }
    for (int y = h - 1; y >= 0; y--) { for (int x = w - 1; x >= 0; x--) { nearer(x, y, 1, 0);  nearer(x, y, 1, 1);   nearer(x, y, 0, 1);  nearer(x, y, -1, 1); } }
    return d;
}

// the cells of size x size pixels that hold a pixel of the mask or touch such a cell: 1 = drawn anew
inline std::vector<uint8_t> picture_mask_cells(const picture_mask & mask, int w, int h, int size) {
    const int cw = w / size, ch = h / size;
    std::vector<uint8_t> res((size_t) cw * ch, 0);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if (!mask[(size_t) y * w + x]) { continue; }
            const int cx = x / size, cy = y / size;
            for (int b = std::max(0, cy - 1); b <= std::min(ch - 1, cy + 1); b++) { for (int a = std::max(0, cx - 1); a <= std::min(cw - 1, cx + 1); a++) { res[(size_t) b * cw + a] = 1; } }
        }
    }
    return res;
}

// outside of the mask the pixels of the original come back: exactly from edge pixels on, mixed in between. rgba: of the result, rgb: of the original
inline void picture_mask_apply(unsigned char * rgba, const unsigned char * rgb, const picture_mask & mask, int w, int h, int edge) {
    const auto d = picture_mask_distance(mask, w, h);
    for (size_t i = 0; i < d.size(); i++) {
        const float keep = std::min(1.0f, d[i] / edge);
        for (int c = 0; c < 3; c++) { rgba[i * 4 + c] = (unsigned char) std::lround(rgba[i * 4 + c] * (1 - keep) + rgb[i * 3 + c] * keep); }
        if (keep >= 1.0f) { rgba[i * 4 + 3] = 255; }
    }
}

// what an edit changed. It shifts the colours of the whole picture a little: that is measured first and taken out of rgba again.
// Empty: everything changed or nothing
inline picture_mask picture_mask_changed(unsigned char * rgba, const unsigned char * rgb, int w, int h) {
    constexpr int CELL = 8;
    const int cw = w / CELL, ch = h / CELL;
    const size_t n = (size_t) cw * ch;
    if (n == 0) { return {}; }
    std::vector<float> a(n * 3, 0.0f), b(n * 3, 0.0f), off(n, 0.0f); // means of the cells: before, after
    for (int y = 0; y < ch * CELL; y++) {
        for (int x = 0; x < cw * CELL; x++) {
            const size_t cell = (size_t) (y / CELL) * cw + x / CELL, i = (size_t) y * w + x;
            for (int c = 0; c < 3; c++) { a[cell * 3 + c] += rgb[i * 3 + c] / 64.0f; b[cell * 3 + c] += rgba[i * 4 + c] / 64.0f; }
        }
    }
    float gain[3] = { 1, 1, 1 }, shift[3] = { 0, 0, 0 };
    std::vector<uint8_t> same(n, 1);
    std::vector<float> sorted;
    float middle = 0;
    for (int round = 0; round < 8; round++) { // a line through the cells that did not change, which are those near the line
        for (int c = 0; c < 3; c++) {
            double k = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
            for (size_t i = 0; i < n; i++) {
                if (!same[i]) { continue; }
                const double x = a[i * 3 + c], y = b[i * 3 + c];
                k++; sx += x; sy += y; sxx += x * x; sxy += x * y;
            }
            const double var = k * sxx - sx * sx;
            gain[c]  = k > 1 && var > k * k ? (float) std::min(2.0, std::max(0.5, (k * sxy - sx * sy) / var)) : 1.0f;
            shift[c] = k > 0 ? (float) ((sy - gain[c] * sx) / k) : 0.0f;
        }
        for (size_t i = 0; i < n; i++) {
            off[i] = 0;
            for (int c = 0; c < 3; c++) { off[i] = std::max(off[i], std::fabs(b[i * 3 + c] - gain[c] * a[i * 3 + c] - shift[c])); }
        }
        sorted = off;
        std::nth_element(sorted.begin(), sorted.begin() + n / 2, sorted.end());
        middle = sorted[n / 2];
        for (size_t i = 0; i < n; i++) { same[i] = off[i] <= std::max(1.0f, 2 * middle); }
    }
    const float limit = std::max(12.0f, 4 * middle);
    std::vector<uint8_t> cells(n);
    for (size_t i = 0; i < n; i++) { cells[i] = off[i] > limit; }
    // small spots go, holes are filled
    const auto regions = [&](uint8_t value, size_t least, bool inner) {
        std::vector<uint8_t> seen(n, 0);
        for (size_t start = 0; start < n; start++) {
            if (seen[start] || cells[start] != value) { continue; }
            std::vector<size_t> all = { start };
            seen[start] = 1;
            bool border = false;
            for (size_t k = 0; k < all.size(); k++) {
                const int x = (int) (all[k] % cw), y = (int) (all[k] / cw);
                border = border || x == 0 || y == 0 || x == cw - 1 || y == ch - 1;
                for (const auto & [dx, dy] : { std::pair { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 } }) {
                    if (x + dx < 0 || x + dx >= cw || y + dy < 0 || y + dy >= ch) { continue; }
                    const size_t to = (size_t) (y + dy) * cw + x + dx;
                    if (!seen[to] && cells[to] == value) { seen[to] = 1; all.push_back(to); }
                }
            }
            if (inner ? !border : all.size() < least) { for (const size_t i : all) { cells[i] = !value; } }
        }
    };
    regions(1, std::max<size_t>(3, n / 2000), false);
    regions(0, 0, true);
    const size_t changed = std::count(cells.begin(), cells.end(), 1);
    if (changed == 0 || changed > n * 9 / 10) { return {}; }
    for (size_t i = 0; i < (size_t) w * h; i++) { for (int c = 0; c < 3; c++) { rgba[i * 4 + c] = (unsigned char) std::lround(std::min(255.0f, std::max(0.0f, (rgba[i * 4 + c] - shift[c]) / gain[c]))); } }
    picture_mask res((size_t) w * h, 0);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const int cx = std::min(cw - 1, x / CELL), cy = std::min(ch - 1, y / CELL);
            uint8_t on = 0; // one cell more on each side
            for (int q = std::max(0, cy - 1); q <= std::min(ch - 1, cy + 1); q++) { for (int p = std::max(0, cx - 1); p <= std::min(cw - 1, cx + 1); p++) { on |= cells[(size_t) q * cw + p]; } }
            res[(size_t) y * w + x] = on ? 255 : 0;
        }
    }
    return res;
}
