#pragma once

// GEM-X: what stands around its networks. From the points of a person in the frames of a clip to a body that moves, written as .glb.
// Ported from gem-x.cpp (LocalAI, Apache 2.0) and GEM-X (NVIDIA, Apache 2.0); the body is MHR (Meta, Apache 2.0), the skeleton SOMA (NVIDIA, Apache 2.0).

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace body_motion {

using vec = std::array<float, 3>;
using mat = std::array<float, 9>; // row by row
using numbers = std::map<std::string, std::vector<float>>; // the tables of the model file by name

constexpr int n_points = 77, n_motion = 585, n_contacts = 6, n_out = n_motion + 3 + n_contacts, n_identity = 45, n_scales = 69;
constexpr int n_window = 120; // frames that the network sees at once
constexpr float fps = 30.0f;  // of the motions it learned from
constexpr mat same = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };

inline vec operator+(vec a, const vec & b) { for (int i = 0; i < 3; i++) { a[i] += b[i]; } return a; }
inline vec operator-(vec a, const vec & b) { for (int i = 0; i < 3; i++) { a[i] -= b[i]; } return a; }
inline vec operator*(vec a, float s) { for (float & x : a) { x *= s; } return a; }
inline float dot(const vec & a, const vec & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline float length(const vec & a) { return std::sqrt(dot(a, a)); }
inline vec cross(const vec & a, const vec & b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
inline vec unit(const vec & a) { return a * (1.0f / std::max(length(a), 1e-12f)); }
inline mat turned_back(const mat & a) { return { a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8] }; }
inline vec operator*(const mat & a, const vec & b) { return { a[0] * b[0] + a[1] * b[1] + a[2] * b[2], a[3] * b[0] + a[4] * b[1] + a[5] * b[2], a[6] * b[0] + a[7] * b[1] + a[8] * b[2] }; }
inline mat operator*(const mat & a, const mat & b) {
    mat res = {};
    for (int r = 0; r < 3; r++) { for (int c = 0; c < 3; c++) { for (int k = 0; k < 3; k++) { res[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c]; } } }
    return res;
}
inline vec vec_at(const std::vector<float> & v, size_t i) { return { v[i * 3], v[i * 3 + 1], v[i * 3 + 2] }; }

inline mat turn_about(const vec & axis, float angle) {
    const float c = std::cos(angle), s = std::sin(angle), k = 1.0f - c, x = axis[0], y = axis[1], z = axis[2];
    return { c + x * x * k, x * y * k - z * s, x * z * k + y * s, y * x * k + z * s, c + y * y * k, y * z * k - x * s, z * x * k - y * s, z * y * k + x * s, c + z * z * k };
}
// two rows of a turn, the second as far as it stands across the first
inline mat turn_of_six(const float * v) {
    const vec a = unit({ v[0], v[1], v[2] }), w = { v[3], v[4], v[5] }, b = unit(w - a * dot(a, w)), c = cross(a, b);
    return { a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2] };
}
inline std::array<float, 4> quaternion(const mat & m) { // x, y, z, w
    const float s[4] = { 1 + m[0] + m[4] + m[8], 1 + m[0] - m[4] - m[8], 1 - m[0] + m[4] - m[8], 1 - m[0] - m[4] + m[8] };
    const int i = (int) (std::max_element(s, s + 4) - s);
    std::array<float, 4> q = i == 0 ? std::array<float, 4>{ m[7] - m[5], m[2] - m[6], m[3] - m[1], s[0] } : i == 1 ? std::array<float, 4>{ s[1], m[3] + m[1], m[2] + m[6], m[7] - m[5] }
        : i == 2 ? std::array<float, 4>{ m[3] + m[1], s[2], m[5] + m[7], m[2] - m[6] } : std::array<float, 4>{ m[6] + m[2], m[7] + m[5], s[3], m[3] - m[1] };
    const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (float & x : q) { x /= n; }
    return q;
}

//
// finding the person
//

struct box { float x0, y0, x1, y1, score; };
struct square { float x, y, size; }; // centre and side of what the networks see of a frame

inline float overlap(const box & a, const box & b) {
    const float w = std::max(0.0f, std::min(a.x1, b.x1) - std::max(a.x0, b.x0)), h = std::max(0.0f, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
    return w * h / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - w * h + 1e-7f);
}

constexpr int n_finder = 640; // a side of the picture that the finder reads, in pixels; it gets every second pixel of every second row, four times
// rgb: 3 bytes a pixel. ratio: how much smaller the picture became
inline std::vector<float> finder_input(const unsigned char * rgb, int w, int h, float & ratio) {
    const double r = std::min((double) n_finder / h, (double) n_finder / w);
    ratio = (float) r;
    const int to_w = std::max(1, (int) (w * r)), to_h = std::max(1, (int) (h * r)), half = n_finder / 2;
    struct place { int a, b; float t; };
    const auto places = [](int n, int from) {
        std::vector<place> res;
        for (int i = 0; i < n; i++) {
            const float at = (float) ((i + 0.5) * from / n - 0.5);
            const int a = (int) std::floor(at);
            res.push_back({ std::clamp(a, 0, from - 1), std::clamp(a + 1, 0, from - 1), at - a });
        }
        return res;
    };
    const auto xs = places(to_w, w), ys = places(to_h, h);
    std::vector<float> res((size_t) 12 * half * half, 114.0f);
    for (int y = 0; y < to_h; y++) {
        for (int x = 0; x < to_w; x++) {
            for (int c = 0; c < 3; c++) { // blue first
                const auto at = [&](int px, int py) { return (float) rgb[((size_t) py * w + px) * 3 + 2 - c]; };
                const float top = at(xs[x].a, ys[y].a) * (1 - xs[x].t) + at(xs[x].b, ys[y].a) * xs[x].t, low = at(xs[x].a, ys[y].b) * (1 - xs[x].t) + at(xs[x].b, ys[y].b) * xs[x].t;
                res[((size_t) ((x % 2) * 6 + (y % 2) * 3 + c) * half + y / 2) * half + x / 2] = std::round(top * (1 - ys[y].t) + low * ys[y].t);
            }
        }
    }
    return res;
}

// out: for cells of 8, 16 and 32 pixels how much each is a person, its box (4 planes) and how much it is a thing
inline std::vector<box> people(const std::vector<float> & out, float ratio, float least = 0.5f, float alike = 0.45f) {
    std::vector<box> all, res;
    const auto share = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    const float * p = out.data();
    for (int step : { 8, 16, 32 }) {
        const int n = n_finder / step, n_cells = n * n;
        for (int i = 0; i < n_cells; i++) {
            const float score = share(p[i]) * share(p[5 * n_cells + i]);
            if (score < least) { continue; }
            const float * b = p + n_cells + i;
            const float x = (b[0] + i % n) * step / ratio, y = (b[n_cells] + i / n) * step / ratio;
            const float w = std::exp(std::clamp(b[2 * n_cells], -20.0f, 20.0f)) * step / ratio, h = std::exp(std::clamp(b[3 * n_cells], -20.0f, 20.0f)) * step / ratio;
            all.push_back({ x - w / 2, y - h / 2, x + w / 2, y + h / 2, score });
        }
        p += 6 * n_cells;
    }
    std::stable_sort(all.begin(), all.end(), [](const box & a, const box & b) { return a.score > b.score; });
    for (const auto & b : all) { if (std::none_of(res.begin(), res.end(), [&](const box & k) { return overlap(b, k) > alike; })) { res.push_back(b); } }
    return res;
}
// the one from the frame before, else the largest. before: its box, size 0 = none yet
inline const box * the_person(const std::vector<box> & all, const box & before) {
    const box * res = nullptr;
    float best = 0.3f;
    for (const auto & b : all) { if (const float o = overlap(b, before); o >= best) { best = o; res = &b; } }
    if (res) { return res; }
    for (const auto & b : all) { if (!res || (b.x1 - b.x0) * (b.y1 - b.y0) > (res->x1 - res->x0) * (res->y1 - res->y0)) { res = &b; } }
    return res;
}
inline square around(const box & b) { return { (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, std::max(b.y1 - b.y0, (b.x1 - b.x0) / 0.75f) * 1.2f }; }

//
// its points
//

constexpr int crop_w = 192, crop_h = 256, patch = 16, heat_w = 48, heat_h = 64;
constexpr int n_patches = crop_w / patch * (crop_h / patch);

// [3 * 16 * 16, patches] (colour, row, column) and behind it the same picture mirrored
inline void add_patches(const unsigned char * rgb, int w, int h, const square & s, std::vector<float> & out) {
    static constexpr float mean[3] = { 0.485f, 0.456f, 0.406f }, spread[3] = { 0.229f, 0.224f, 0.225f };
    std::vector<float> crop((size_t) 3 * crop_w * crop_h);
    const double x0 = s.x - s.size * 0.5, y0 = s.y - s.size * 0.5;
    for (int y = 0; y < crop_h; y++) {
        for (int x = 0; x < crop_w; x++) {
            const double px = x0 + (x + 32) * (double) s.size / 255.0, py = y0 + y * (double) s.size / 255.0;
            const int ix = (int) std::floor(px), iy = (int) std::floor(py);
            const float tx = (float) (px - ix), ty = (float) (py - iy);
            for (int c = 0; c < 3; c++) {
                const auto at = [&](int a, int b) { return a < 0 || b < 0 || a >= w || b >= h ? 0.0f : (float) rgb[((size_t) b * w + a) * 3 + 2 - c]; }; // blue first: so it was published
                const float v = (at(ix, iy) * (1 - tx) + at(ix + 1, iy) * tx) * (1 - ty) + (at(ix, iy + 1) * (1 - tx) + at(ix + 1, iy + 1) * tx) * ty;
                crop[((size_t) c * crop_h + y) * crop_w + x] = (std::round(v) / 255.0f - mean[c]) / spread[c];
            }
        }
    }
    for (bool mirrored : { false, true }) {
        for (int p = 0; p < n_patches; p++) {
            for (int i = 0; i < 3 * patch * patch; i++) {
                const int x = p % (crop_w / patch) * patch + i % patch, y = p / (crop_w / patch) * patch + i / patch % patch;
                out.push_back(crop[((size_t) (i / (patch * patch)) * crop_h + y) * crop_w + (mirrored ? crop_w - 1 - x : x)]);
            }
        }
    }
}

inline int other_side(int i) { // the same point of the other half of the body
    if (i == 9 || i == 10) { return 19 - i; }
    if (i >= 11 && i <= 38) { return i + 28; }
    if (i >= 39 && i <= 66) { return i - 28; }
    if (i >= 67 && i <= 71) { return i + 5; }
    return i >= 72 ? i - 5 : i;
}

// heat: [points, cells] of the picture and of the mirrored one. out: x, y in pixels of the frame and how sure
inline void add_points(const float * heat, const square & s, std::vector<float> & out) {
    const float * mirrored = heat + (size_t) n_points * heat_w * heat_h;
    for (int j = 0; j < n_points; j++) {
        const auto value = [&](int x, int y) { return 0.5f * (heat[(size_t) (y * heat_w + x) * n_points + j] + mirrored[(size_t) (y * heat_w + heat_w - 1 - x) * n_points + other_side(j)]); };
        int bx = 0, by = 0;
        float most = -std::numeric_limits<float>::infinity();
        for (int y = 0; y < heat_h; y++) { for (int x = 0; x < heat_w; x++) { if (const float v = value(x, y); v > most) { most = v; bx = x; by = y; } } }
        const auto quarter = [](float d) { return d > 0 ? 0.25f : d < 0 ? -0.25f : 0.0f; };
        float x = (float) bx, y = (float) by;
        if (bx > 1 && bx < heat_w - 1) { x += quarter(value(bx + 1, by) - value(bx - 1, by)); }
        if (by > 1 && by < heat_h - 1) { y += quarter(value(bx, by + 1) - value(bx, by - 1)); }
        out.insert(out.end(), { x / heat_w * s.size * 0.75f + s.x - s.size * 0.375f, y / heat_h * s.size + s.y - s.size * 0.5f, most });
    }
}

// the share of frames that show both knees and ankles: what is not seen is guessed, and a guessed leg kneels
inline float legs_seen(const std::vector<float> & points) {
    const size_t n = points.size() / (n_points * 3);
    size_t seen = 0;
    for (size_t f = 0; f < n; f++) {
        bool all = true;
        for (int j : { 68, 69, 73, 74 }) { all = all && points[(f * n_points + j) * 3 + 2] > 0.5f; }
        seen += all;
    }
    return n > 0 ? (float) seen / n : 0.0f;
}

// the clip with as many frames a second as the network learned: what lies between two frames is taken between them
inline void at_its_rate(float from, std::vector<float> & points, std::vector<square> & squares) {
    const int n = (int) squares.size();
    if (!(from > 0.0f) || n < 2 || std::abs(from - fps) < 0.01f) { return; }
    const int to = std::max(1, (int) std::lround((n - 1) / (double) from * fps) + 1);
    std::vector<float> p;
    std::vector<square> s;
    for (int i = 0; i < to; i++) {
        const double at = std::min((double) n - 1, i * (double) from / fps);
        const int a = std::min((int) at, n - 2);
        const float t = (float) (at - a);
        for (int k = 0; k < n_points * 3; k++) { p.push_back(points[(size_t) a * n_points * 3 + k] * (1 - t) + points[(size_t) (a + 1) * n_points * 3 + k] * t); }
        const auto & u = squares[a], & v = squares[a + 1];
        s.push_back({ u.x * (1 - t) + v.x * t, u.y * (1 - t) + v.y * t, u.size * (1 - t) + v.size * t });
    }
    points  = std::move(p);
    squares = std::move(s);
}

//
// what the network of the motion reads
//

constexpr int read_points[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 18, 28, 39, 40, 41, 42, 46, 56, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76 };
constexpr int n_read = (int) (sizeof(read_points) / sizeof(read_points[0]));
struct seen { std::vector<float> xy, there, camera, known; std::vector<int32_t> pos; };
inline seen seen_of(const std::vector<float> & points, const std::vector<square> & squares, int from, int n, int w, int h) {
    seen res;
    const float focus = (float) std::max(w, h); // the lens is not known: as its publisher takes it
    for (int f = from; f < from + n; f++) {
        const auto & s = squares[f];
        const float * p = &points[(size_t) f * n_points * 3];
        for (int j : read_points) {
            const float dx = p[j * 3] - s.x, dy = p[j * 3 + 1] - s.y;
            res.xy.insert(res.xy.end(), { 2 * dx / s.size, 2 * dy / s.size });
            res.there.push_back(p[j * 3 + 2] > 0.5f && std::abs(dx) <= s.size / 2 && std::abs(dy) <= s.size / 2 ? 1.0f : 0.0f);
        }
        int sure = 0;
        for (int j = 0; j < n_points; j++) { sure += p[j * 3 + 2] > 0.5f; }
        res.known.push_back(sure > 3 ? 1.0f : 0.0f);
        res.camera.insert(res.camera.end(), { (s.x - w / 2.0f) / focus, (s.y - h / 2.0f) / focus, s.size / focus });
        res.pos.push_back(f - from);
    }
    return res;
}

//
// what it gives
//

struct moves {
    std::vector<std::array<mat, n_points>> turns; // of each frame: the hips in the world, all others against the part that holds them, as the network tells them
    std::vector<vec> at;                          // the hips in the world, in meters, up is y
    std::vector<float> contacts;                  // of each frame, above 0: this foot or hand stands still
    std::vector<float> identity, scales;          // of the body, one for the clip
};

// out: [n_out, frames], windows one behind the other
inline moves moves_of(const std::vector<float> & out, const numbers & t) {
    moves res;
    const int n = (int) (out.size() / n_out);
    const auto & mean = t.at("motion.mean"), & spread = t.at("motion.std"), & parts = t.at("output.scale_components"), & usual = t.at("output.scale_mean");
    const auto value = [&](const float * o, int i) { return o[i] * std::max(spread[i], 1.0f) + mean[i]; };
    std::vector<double> identity(n_identity), scales(n_scales);
    vec at = {};
    for (int f = 0; f < n; f++) {
        const float * o = &out[(size_t) f * n_out];
        for (int i = 0; i < n_identity; i++) { identity[i] += value(o, 456 + i) / n; }
        for (int i = 0; i < n_scales; i++) {
            float s = usual[i];
            for (int k = 0; k < 28; k++) { s += parts[(size_t) i * 28 + k] * o[501 + k]; }
            scales[i] += (s * std::max(spread[501 + i], 1.0f) + mean[501 + i]) / n;
        }
        float v[n_motion];
        for (int i = 0; i < n_motion; i++) { v[i] = value(o, i); }
        std::array<mat, n_points> turns;
        turns[0] = turn_of_six(v + 576); // against the ground. The camera stands still, so this is the turn in the world
        for (int j = 1; j < n_points; j++) { turns[j] = turn_of_six(v + (j - 1) * 6); }
        res.turns.push_back(turns);
        res.at.push_back(at);
        at = at + turns[0] * vec{ v[582], v[583], v[584] };
        res.contacts.insert(res.contacts.end(), o + n_motion + 3, o + n_out);
    }
    res.identity.assign(identity.begin(), identity.end());
    res.scales.assign(scales.begin(), scales.end());
    res.scales[0] = std::clamp(res.scales[0], 0.7f, 1.0f);
    return res;
}

//
// the body
//

// the turn that takes `from` best to `to`: the quaternion of Horn, found by steps towards the largest eigenvector
inline mat best_turn(const std::vector<vec> & to, const std::vector<vec> & from) {
    if (to.size() == 1) { // the shortest way
        const vec a = unit(from[0]), b = unit(to[0]), axis = cross(a, b);
        const float s = length(axis), c = dot(a, b);
        if (s < 1e-7f) { return c > 0 ? same : turn_about(unit(cross(a, std::abs(a[0]) > 0.6f ? vec{ 0, 1, 0 } : vec{ 1, 0, 0 })), 3.14159265f); }
        return turn_about(unit(axis), std::atan2(s, c));
    }
    double m[3][3] = {}, all = 0;
    for (size_t n = 0; n < to.size(); n++) { for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) { m[i][j] += (double) from[n][i] * to[n][j]; } } }
    double k[4][4] = {
        { m[0][0] + m[1][1] + m[2][2], m[1][2] - m[2][1], m[2][0] - m[0][2], m[0][1] - m[1][0] }, { 0, m[0][0] - m[1][1] - m[2][2], m[0][1] + m[1][0], m[2][0] + m[0][2] },
        { 0, 0, -m[0][0] + m[1][1] - m[2][2], m[1][2] + m[2][1] }, { 0, 0, 0, -m[0][0] - m[1][1] + m[2][2] } };
    for (int i = 0; i < 4; i++) { for (int j = 0; j < i; j++) { k[i][j] = k[j][i]; } }
    double v[4][4] = { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 } };
    for (int round = 0; round < 32; round++) { // Jacobi
        all = 0;
        for (int p = 0; p < 4; p++) {
            for (int q = p + 1; q < 4; q++) {
                all += std::abs(k[p][q]);
                if (k[p][q] == 0) { continue; }
                const double tau = (k[q][q] - k[p][p]) / (2 * k[p][q]), t = (tau >= 0 ? 1 : -1) / (std::abs(tau) + std::sqrt(1 + tau * tau)), c = 1 / std::sqrt(1 + t * t), s = t * c;
                for (int r = 0; r < 4; r++) { const double x = k[r][p], y = k[r][q]; k[r][p] = c * x - s * y; k[r][q] = s * x + c * y; }
                for (int r = 0; r < 4; r++) { const double x = k[p][r], y = k[q][r]; k[p][r] = c * x - s * y; k[q][r] = s * x + c * y; }
                for (int r = 0; r < 4; r++) { const double x = v[r][p], y = v[r][q]; v[r][p] = c * x - s * y; v[r][q] = s * x + c * y; }
            }
        }
        if (all == 0) { break; }
    }
    int b = 0;
    for (int i = 1; i < 4; i++) { if (k[i][i] > k[b][b]) { b = i; } }
    const float w = (float) v[0][b], x = (float) v[1][b], y = (float) v[2][b], z = (float) v[3][b];
    return { 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y) };
}

struct frame_of { vec at; mat turn; float scale; }; // of a joint: where it is, how it is turned, how large it makes what hangs on it
inline mat turn_of(float x, float y, float z, float w) {
    const float s = 2.0f / (x * x + y * y + z * z + w * w);
    return { 1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w), s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w), s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y) };
}
inline frame_of operator*(const frame_of & a, const frame_of & b) { return { a.at + (a.turn * b.at) * a.scale, a.turn * b.turn, a.scale * b.scale }; }

struct body {
    std::vector<vec> corners;                     // in the pose of `at` and `turns`, in meters
    std::vector<std::array<uint32_t, 3>> faces;
    std::vector<std::array<std::pair<float, int>, 4>> holds; // of each corner the joints that move it, the strongest first
    std::array<vec, n_points> at, ways;           // joints in the world, and against the joint that holds them
    std::array<mat, n_points> turns;
    std::array<int, n_points> parents;            // -1: the hips
    std::array<mat, n_points> usual;              // how the joints stand when nothing is turned
};

inline body body_of(const numbers & t, const std::vector<float> & identity, const std::vector<float> & scales) {
    const auto table = [&](const char * name, size_t n) -> const std::vector<float> & {
        const auto it = t.find(name);
        if (it == t.end() || it->second.size() != n) { throw std::runtime_error(std::string("the model file has no table ") + name + " as it has to be"); }
        return it->second;
    };
    constexpr int n_joints = 127, n_corners = 595, n_faces = 1186, n_skin = 1747, n_fine = 4505, n_soma = n_points + 1;
    const auto & offsets = table("mhr.offsets", n_joints * 3), & before = table("mhr.prerotations", n_joints * 4), & parents = table("mhr.parents", n_joints), & sums = table("mhr.parameter_matrix", 889 * 204);
    const auto & back = table("mhr.inverse_bind", n_joints * 8), & shapes = table("mhr.shape_vectors", (size_t) n_identity * n_corners * 3), & base = table("mhr.base_shape", n_corners * 3), & faces = table("mhr.faces", n_faces * 3);
    const auto & skin_joints = table("mhr.skin_joints", n_skin), & skin_corners = table("mhr.skin_vertices", n_skin), & skin_weights = table("mhr.skin_weights", n_skin);
    const float meters = 0.01f * scales.at(0);
    // the small body in the pose it is described in
    std::vector<frame_of> joints(n_joints);
    for (int j = 0; j < n_joints; j++) {
        float p[7] = {};
        for (int r = 0; r < 7; r++) { for (int c = 0; c < 68; c++) { p[r] += sums[(size_t) (j * 7 + r) * 204 + 136 + c] * scales.at(1 + c); } }
        const mat own = turn_about({ 0, 0, 1 }, p[5]) * turn_about({ 0, 1, 0 }, p[4]) * turn_about({ 1, 0, 0 }, p[3]);
        const float * q = &before[j * 4];
        const frame_of local = { vec{ p[0], p[1], p[2] } + vec_at(offsets, j), turn_of(q[0], q[1], q[2], q[3]) * own, std::exp2(p[6]) };
        joints[j] = j ? joints[(size_t) parents[j]] * local : local;
    }
    std::vector<vec> plain(n_corners), corners(n_corners, vec{});
    for (int v = 0; v < n_corners; v++) {
        plain[v] = vec_at(base, v);
        for (int i = 0; i < n_identity; i++) { plain[v] = plain[v] + vec_at(shapes, (size_t) i * n_corners + v) * identity.at(i); }
    }
    for (int i = 0; i < n_skin; i++) {
        const int j = (int) skin_joints[i], v = (int) skin_corners[i];
        const float * b = &back[j * 8];
        const frame_of all = joints[j] * frame_of{ { b[0], b[1], b[2] }, turn_of(b[3], b[4], b[5], b[6]), b[7] };
        corners[v] = corners[v] + (all.at + (all.turn * plain[v]) * all.scale) * (skin_weights[i] * meters);
    }
    // the fine body, only to find where its skeleton lies
    const auto & fine_face = table("soma.transfer_face_ids", n_fine), & fine_at = table("soma.transfer_barycentric", n_fine * 4);
    std::vector<vec> fine(n_fine);
    for (int v = 0; v < n_fine; v++) {
        const size_t f = (size_t) fine_face[v] * 3;
        const vec a = corners[(size_t) faces[f]], b = corners[(size_t) faces[f + 1]], c = corners[(size_t) faces[f + 2]], d = a + cross(b - a, c - a) * (1.0f / meters); // the normal counts in the units of the small body
        fine[v] = a * fine_at[v * 4] + b * fine_at[v * 4 + 1] + c * fine_at[v * 4 + 2] + d * fine_at[v * 4 + 3];
    }
    const auto & rows = table("soma.rbf_crow", n_soma + 1), & soma_parents = table("soma.parents", n_soma), & bind = table("soma.bind_world", n_soma * 16), & rest = table("soma.rest_world", n_soma * 16);
    const auto & cols = t.at("soma.rbf_columns"), & shares = t.at("soma.rbf_values"), & turn_rows = table("soma.rotation_crow", n_soma + 1), & turn_corners = t.at("soma.rotation_vertices"), & turn_from = t.at("soma.rotation_reference");
    const auto turn_at = [](const std::vector<float> & m, int j) { const float * p = &m[(size_t) j * 16]; return mat{ p[0], p[1], p[2], p[4], p[5], p[6], p[8], p[9], p[10] }; };
    const auto place_at = [](const std::vector<float> & m, int j) { const float * p = &m[(size_t) j * 16]; return vec{ p[3], p[7], p[11] }; };
    std::vector<vec> at(n_soma, vec{});
    std::vector<mat> turns(n_soma);
    std::vector<std::vector<int>> held(n_soma);
    for (int j = 0; j < n_soma; j++) {
        for (size_t i = (size_t) rows[j]; i < (size_t) rows[j + 1]; i++) { at[j] = at[j] + fine.at((size_t) cols.at(i)) * shares.at(i); }
        turns[j] = turn_at(bind, j);
        if (j > 0) { held.at((size_t) soma_parents[j]).push_back(j); }
    }
    at[0] = place_at(bind, 0); // what holds all of it does not move with the body
    for (int j = 1; j < n_soma; j++) {
        if (held[j].empty()) { turns[j] = turns[(size_t) soma_parents[j]]; continue; }
        std::vector<vec> to, from;
        for (size_t i = (size_t) turn_rows[j]; i < (size_t) turn_rows[j + 1]; i++) { to.push_back(fine.at((size_t) turn_corners.at(i)) - at[j]); from.push_back(vec_at(turn_from, i)); }
        const mat first = best_turn(to, from);
        to.clear(); from.clear();
        for (int c : held[j]) { from.push_back(first * (place_at(bind, c) - place_at(bind, j))); to.push_back(at[c] - at[j]); }
        turns[j] = best_turn(to, from) * first * turns[j];
    }
    body res;
    res.corners = corners;
    for (int j = 0; j < n_points; j++) {
        const int p = (int) soma_parents[j + 1];
        res.parents[j] = p - 1;
        res.at[j]      = at[j + 1];
        res.turns[j]   = turns[j + 1];
        res.ways[j]    = turned_back(turns[p]) * (at[j + 1] - at[p]);
        res.usual[j]   = turn_at(rest, j + 1);
    }
    // each joint of the small body moves with the bone of the skeleton that it lies on
    std::vector<int> bone(n_joints);
    for (int i = 0; i < n_joints; i++) {
        const vec p = joints[i].at * meters;
        float least = std::numeric_limits<float>::infinity();
        for (int j = 0; j < n_points; j++) { if (const float d = length(p - res.at[j]); d < least) { least = d; bone[i] = j; } }
        if (least < 0.01f) { continue; }
        for (int j = 1; j < n_points; j++) {
            const int from = res.parents[j];
            const vec a = res.at[from], way = res.at[j] - a;
            const float s = std::clamp(dot(p - a, way) / std::max(dot(way, way), 1e-12f), 0.0f, 1.0f), d = length(p - a - way * s);
            if (d < least - 1e-5f) { least = d; bone[i] = from; }
        }
    }
    std::vector<std::map<int, float>> sum(n_corners);
    for (int i = 0; i < n_skin; i++) { sum[(size_t) skin_corners[i]][bone[(size_t) skin_joints[i]]] += skin_weights[i]; }
    for (const auto & s : sum) {
        std::vector<std::pair<float, int>> all;
        for (const auto & [j, w] : s) { all.push_back({ w, j }); }
        std::sort(all.rbegin(), all.rend());
        all.resize(4);
        const float n = all[0].first + all[1].first + all[2].first + all[3].first;
        std::array<std::pair<float, int>, 4> four;
        for (int i = 0; i < 4; i++) { four[i] = { n > 0 ? all[i].first / n : i == 0 ? 1.0f : 0.0f, all[i].second }; }
        res.holds.push_back(four);
    }
    float inside = 0;
    for (int f = 0; f < n_faces; f++) {
        res.faces.push_back({ (uint32_t) faces[f * 3], (uint32_t) faces[f * 3 + 1], (uint32_t) faces[f * 3 + 2] });
        inside += dot(corners[res.faces[f][0]], cross(corners[res.faces[f][1]], corners[res.faces[f][2]]));
    }
    if (inside < 0) { for (auto & f : res.faces) { std::swap(f[1], f[2]); } }
    return res;
}

//
// feet that stand still do stand still
//

inline std::vector<vec> smooth(const std::vector<vec> & v) {
    constexpr int reach = 12;
    std::array<double, 2 * reach + 1> w;
    double sum = 0;
    for (int i = -reach; i <= reach; i++) { sum += w[i + reach] = std::exp(-0.5 * i * i / 9.0); }
    std::vector<vec> res(v.size(), vec{});
    for (int f = 0; f < (int) v.size(); f++) { for (int i = -reach; i <= reach; i++) { res[f] = res[f] + v[std::clamp(f + i, 0, (int) v.size() - 1)] * (float) (w[i + reach] / sum); } }
    return res;
}

// how much these numbers rise from one to the next, as the straight line that fits them best
inline float rise_of(const std::vector<float> & v) {
    const double n = (double) v.size(), mid = (n - 1) / 2;
    double up = 0, all = 0;
    for (size_t i = 0; i < v.size(); i++) { up += (i - mid) * v[i]; all += (i - mid) * (i - mid); }
    return all > 0 ? (float) (up / all) : 0.0f;
}

inline void stand(moves & m, const body & b) {
    const mat half = turn_about({ 0, 1, 0 }, 3.14159265f); // who looks into the camera looks at who sees the file
    for (size_t f = 0; f < m.turns.size(); f++) { m.turns[f][0] = half * m.turns[f][0]; m.at[f] = half * m.at[f]; }
    using joints = std::array<vec, n_points>;
    using turns  = std::array<mat, n_points>;
    joints ways;   // from joint to joint when nothing is turned
    for (int j = 0; j < n_points; j++) { ways[j] = b.parents[j] < 0 ? vec{} : b.usual[b.parents[j]] * b.ways[j]; }
    const auto follow = [&](const turns & local, const vec & at, turns & world, joints & places) {
        for (int j = 0; j < n_points; j++) {
            const int p = b.parents[j];
            world[j]  = p < 0 ? local[j] : world[p] * local[j];
            places[j] = p < 0 ? at : places[p] + world[p] * ways[j];
        }
    };
    const int n = (int) m.turns.size();
    std::vector<turns>  world(n);
    std::vector<joints> places(n);
    for (int f = 0; f < n; f++) { follow(m.turns[f], m.at[f], world[f], places[f]); }
    static constexpr int ends[n_contacts] = { 69, 70, 74, 75, 14, 42 };
    std::vector<vec> at = { m.at[0] };
    for (int f = 1; f < n; f++) { // what stands still and yet moves, moves the whole body back
        const float * c = &m.contacts[(size_t) (f - 1) * n_contacts];
        vec drift = {};
        float sum = 0;
        for (int j = 0; j < n_contacts; j++) { if (c[j] > 0) { const float w = std::exp(std::min(c[j], 30.0f)); sum += w; drift = drift + (places[f][ends[j]] - places[f - 1][ends[j]]) * w; } }
        at.push_back(at[f - 1] + (m.at[f] - m.at[f - 1]) - (sum > 0 ? drift * (1.0f / sum) : vec{}));
    }
    std::vector<float> least; // what is added up over the frames sinks or climbs steadily by its small mistakes. A jump ends where it began and stays
    for (int f = 0; f < n; f++) {
        least.push_back(std::numeric_limits<float>::infinity());
        for (const auto & p : places[f]) { least[f] = std::min(least[f], p[1] - m.at[f][1] + at[f][1]); }
    }
    const float rise = rise_of(least);
    for (int f = 0; f < n; f++) { at[f][1] -= rise * f; }
    const auto even = smooth(at);
    float ground = std::numeric_limits<float>::infinity();
    for (int f = 0; f < n; f++) {
        at[f][0] = even[f][0]; at[f][2] = even[f][2];
        for (const auto & p : places[f]) { ground = std::min(ground, p[1] - m.at[f][1] + at[f][1]); }
    }
    for (int f = 0; f < n; f++) { at[f][1] -= ground; follow(m.turns[f], at[f], world[f], places[f]); }
    auto wanted = places;
    for (int f = 1; f < n; f++) {
        for (int j = 0; j < n_contacts; j++) {
            const float still = 1.0f / (1.0f + std::exp(-m.contacts[(size_t) (f - 1) * n_contacts + j]));
            wanted[f][ends[j]] = wanted[f - 1][ends[j]] * still + places[f][ends[j]] * (1 - still);
        }
    }
    static constexpr int chains[4][5] = { { 0, 67, 68, 69, 70 }, { 0, 72, 73, 74, 75 }, { 3, 11, 12, 13, 14 }, { 3, 39, 40, 41, 42 } };
    for (int f = 0; f < n; f++) {
        for (int i = 0; i < 4; i++) {
            const int last = i < 2 ? 3 : 4, end = chains[i][last]; // of a leg the ankle, of an arm the hand
            for (int round = 0; round < 2; round++) {
                for (int k = 1; k < last; k++) {
                    const int j = chains[i][k];
                    const vec from = places[f][end] - places[f][j], to = wanted[f][end] - places[f][j], axis = cross(from, to);
                    if (length(axis) < 1e-9f) { continue; }
                    const mat turned = turn_about(unit(axis), std::atan2(length(axis), dot(from, to)) * (k + 1) / 5.0f) * world[f][j];
                    m.turns[f][j] = turned_back(world[f][b.parents[j]]) * turned;
                    follow(m.turns[f], at[f], world[f], places[f]);
                }
            }
        }
    }
    m.at = at;
}

//
// .glb: the skeleton, the body on it and how both move
//

// body_t, moves_t: body and moves, or the same of another skeleton
template <typename body_t, typename moves_t>
bool write_glb(const std::string & path, const body_t & b, const moves_t & m, const std::vector<std::string> & names, const std::vector<float> & first = {}) { // first: each joint as the first picture shows it, across, down, how sure
    using json = nlohmann::json;
    const int n_points = (int) b.parents.size();
    std::string bin;
    json views = json::array(), values = json::array();
    const auto add = [&](const void * data, size_t size, int type, const char * shape, size_t n) {
        views.push_back({ { "buffer", 0 }, { "byteOffset", bin.size() }, { "byteLength", size } });
        bin.append((const char *) data, size);
        bin.resize((bin.size() + 3) / 4 * 4, '\0');
        values.push_back({ { "bufferView", views.size() - 1 }, { "componentType", type }, { "count", n }, { "type", shape } });
        return values.size() - 1;
    };
    const size_t n = m.turns.size();
    const auto local = [&](size_t f, int j) { return quaternion((b.parents[j] < 0 ? same : turned_back(b.usual[b.parents[j]])) * m.turns[f][j] * b.usual[j]); };
    json nodes = json::array(), samplers = json::array(), channels = json::array(), joints = json::array();
    std::vector<float> times(n), back;
    for (size_t f = 0; f < n; f++) { times[f] = f / fps; }
    const size_t i_times = add(times.data(), n * sizeof(float), 5126, "SCALAR", n);
    values[i_times]["min"] = { times.front() };
    values[i_times]["max"] = { times.back() };
    const auto move = [&](int node, const char * what, size_t i) {
        channels.push_back({ { "sampler", samplers.size() }, { "target", { { "node", node }, { "path", what } } } });
        samplers.push_back({ { "input", i_times }, { "output", i }, { "interpolation", "LINEAR" } });
    };
    for (int j = 0; j < n_points; j++) {
        std::vector<std::array<float, 4>> turns(n);
        for (size_t f = 0; f < n; f++) {
            turns[f] = local(f, j);
            if (f > 0) { // the short way
                float d = 0;
                for (int k = 0; k < 4; k++) { d += turns[f][k] * turns[f - 1][k]; }
                if (d < 0) { for (float & x : turns[f]) { x = -x; } }
            }
        }
        nodes.push_back({ { "name", names.at(j) }, { "translation", b.parents[j] < 0 ? m.at[0] : b.ways[j] }, { "rotation", turns[0] } });
        if (b.parents[j] >= 0) { nodes[b.parents[j]]["children"].push_back(j); }
        joints.push_back(j);
        move(j, "rotation", add(turns.data(), n * sizeof(turns[0]), 5126, "VEC4", n));
        const mat r = turned_back(b.turns[j]);
        const vec p = r * b.at[j];
        for (int c = 0; c < 3; c++) { back.insert(back.end(), { r[c], r[3 + c], r[6 + c], 0 }); }
        back.insert(back.end(), { -p[0], -p[1], -p[2], 1 });
    }
    move(0, "translation", add(m.at.data(), n * sizeof(vec), 5126, "VEC3", n));
    std::vector<vec> normals(b.corners.size(), vec{});
    for (const auto & f : b.faces) {
        const vec across = cross(b.corners[f[1]] - b.corners[f[0]], b.corners[f[2]] - b.corners[f[0]]);
        for (uint32_t v : f) { normals[v] = normals[v] + across; }
    }
    vec least = b.corners[0], most = least;
    for (auto & v : normals) { v = unit(v); }
    for (const auto & v : b.corners) { for (int c = 0; c < 3; c++) { least[c] = std::min(least[c], v[c]); most[c] = std::max(most[c], v[c]); } }
    std::vector<std::array<uint16_t, 4>> of;
    std::vector<std::array<float, 4>> weights;
    for (const auto & h : b.holds) {
        of.push_back({});
        weights.push_back({});
        for (int i = 0; i < 4; i++) { of.back()[i] = (uint16_t) (h[i].first > 0 ? h[i].second : 0); weights.back()[i] = h[i].first; }
    }
    const size_t n_v = b.corners.size(), i_at = add(b.corners.data(), n_v * sizeof(vec), 5126, "VEC3", n_v);
    values[i_at]["min"] = least;
    values[i_at]["max"] = most;
    const size_t i_normals = add(normals.data(), n_v * sizeof(vec), 5126, "VEC3", n_v), i_of = add(of.data(), n_v * sizeof(of[0]), 5123, "VEC4", n_v), i_weights = add(weights.data(), n_v * sizeof(weights[0]), 5126, "VEC4", n_v);
    const size_t i_faces = add(b.faces.data(), b.faces.size() * sizeof(b.faces[0]), 5125, "SCALAR", b.faces.size() * 3), i_back = add(back.data(), back.size() * sizeof(float), 5126, "MAT4", n_points);
    nodes.push_back({ { "name", "body" }, { "mesh", 0 }, { "skin", 0 } });
    const json out = {
        { "asset", { { "version", "2.0" }, { "generator", "sparky" }, { "extras", { { "first", first } } } } }, { "scene", 0 }, { "scenes", { { { "nodes", { 0, n_points } } } } }, { "nodes", nodes },
        { "meshes", { { { "primitives", { { { "attributes", { { "POSITION", i_at }, { "NORMAL", i_normals }, { "JOINTS_0", i_of }, { "WEIGHTS_0", i_weights } } }, { "indices", i_faces }, { "material", 0 } } } } } } },
        { "materials", { { { "pbrMetallicRoughness", { { "baseColorFactor", { 0.62, 0.66, 0.72, 1.0 } }, { "metallicFactor", 0.0 }, { "roughnessFactor", 0.7 } } } } } },
        { "skins", { { { "joints", joints }, { "inverseBindMatrices", i_back }, { "skeleton", 0 } } } }, { "animations", { { { "name", "motion" }, { "samplers", samplers }, { "channels", channels } } } },
        { "buffers", { { { "byteLength", bin.size() } } } }, { "bufferViews", views }, { "accessors", values } };
    std::string text = out.dump();
    text.resize((text.size() + 3) / 4 * 4, ' ');
    const uint32_t head[5] = { 0x46546C67u, 2, (uint32_t) (28 + text.size() + bin.size()), (uint32_t) text.size(), 0x4E4F534Au }, second[2] = { (uint32_t) bin.size(), 0x004E4942u };
    std::ofstream f(std::filesystem::u8path(path), std::ios::binary);
    f.write((const char *) head, sizeof(head));
    f.write(text.data(), (std::streamsize) text.size());
    f.write((const char *) second, sizeof(second));
    f.write(bin.data(), (std::streamsize) bin.size());
    f.close();
    return f.good();
}

} // namespace body_motion
