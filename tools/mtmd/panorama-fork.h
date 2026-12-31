#pragma once

#include "voxel-mesh-fork.h"
#include "../../common/splat-file-fork.h"

#include <map>
#include <atomic>
#include <numeric>

// A picture of everything around a point, twice as wide as high, and what is made of it: views for a network that sees distances, one distance for each pixel from what
// these views say, and Gaussians that show the scene. The ways of Orb and Mundus.
// Directions: z is up, the middle of the picture looks along -x. The Gaussians: x right, y down, z ahead.

static constexpr double PANO_PI = 3.14159265358979323846;

using pano_dir = std::array<float, 3>;

inline float pano_dot(const pano_dir & a, const pano_dir & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline pano_dir pano_cross(const pano_dir & a, const pano_dir & b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
inline pano_dir pano_unit(const pano_dir & a, float least = 1e-12f) {
    const float len = std::max(least, std::sqrt(pano_dot(a, a)));
    return { a[0] / len, a[1] / len, a[2] / len };
}

// u, v: 0 to 1 over the picture
inline pano_dir pano_direction(double u, double v) {
    const double turn = (1.0 - u) * 2.0 * PANO_PI, down = v * PANO_PI;
    return { (float) (std::sin(down) * std::cos(turn)), (float) (std::sin(down) * std::sin(turn)), (float) std::cos(down) };
}
inline std::array<float, 2> pano_place(const pano_dir & d) { // d: of length 1
    double turn = std::atan2((double) d[1], (double) d[0]) / (2.0 * PANO_PI);
    turn -= std::floor(turn);
    return { (float) (1.0 - turn), (float) (std::acos(std::clamp((double) d[2], -1.0, 1.0)) / PANO_PI) };
}

// f(row) for all rows, on some threads
template <typename F> inline void pano_rows(int h, F && f) {
    std::atomic<int> next = 0;
    auto work = [&] { for (int y; (y = next++) < h;) { f(y); } };
    std::vector<std::thread> threads;
    for (unsigned i = 1; i < std::clamp(std::min<unsigned>(h, std::thread::hardware_concurrency()), 1u, 16u); i++) { threads.emplace_back(work); }
    work();
    for (auto & t : threads) { t.join(); }
}

// between the middles of the pixels, x and y in pixels. around: the left side follows the right one, else the edge goes on
inline void pano_read(const std::vector<float> & in, int w, int h, int n_values, float x, float y, bool around, float * out) {
    x -= 0.5f;
    y = std::clamp(y - 0.5f, 0.0f, (float) (h - 1));
    if (!around) { x = std::clamp(x, 0.0f, (float) (w - 1)); }
    const int x0 = (int) std::floor(x), y0 = (int) y, y1 = std::min(y0 + 1, h - 1);
    const float fx = x - x0, fy = y - y0;
    const int xa = around ? (x0 % w + w) % w : x0, xb = around ? (xa + 1) % w : std::min(x0 + 1, w - 1);
    for (int c = 0; c < n_values; c++) {
        auto at = [&](int yy, int xx) { return in[((size_t) yy * w + xx) * n_values + c]; };
        out[c] = (at(y0, xa) * (1 - fx) + at(y0, xb) * fx) * (1 - fy) + (at(y1, xa) * (1 - fx) + at(y1, xb) * fx) * fy;
    }
}

inline std::vector<float> pano_resize(const std::vector<float> & in, int w, int h, int n_values, int to_w, int to_h, bool around = false) {
    if (w == to_w && h == to_h) { return in; }
    std::vector<float> res((size_t) to_w * to_h * n_values);
    pano_rows(to_h, [&](int y) {
        for (int x = 0; x < to_w; x++) { pano_read(in, w, h, n_values, (x + 0.5f) * w / to_w, (y + 0.5f) * h / to_h, around, &res[((size_t) y * to_w + x) * n_values]); }
    });
    return res;
}

// to a smaller size: each pixel is the mean of all under it, those near its middle count more. Larger: as pano_resize
inline std::vector<float> pano_shrunk(const std::vector<float> & in, int w, int h, int to_w, int to_h) {
    struct reads { int from; std::vector<float> part; };
    auto of = [](int n, int to) {
        std::vector<reads> res(to);
        const double scale = (double) n / to, wide = std::max(1.0, scale);
        for (int i = 0; i < to; i++) {
            const double middle = (i + 0.5) * scale;
            const int from = std::max(0, (int) (middle - wide + 0.5)), end = std::min(n, (int) (middle + wide + 0.5));
            double sum = 0.0;
            std::vector<double> part;
            for (int j = from; j < end; j++) { part.push_back(std::max(0.0, 1.0 - std::fabs(j + 0.5 - middle) / wide)); sum += part.back(); }
            res[i].from = from;
            for (double p : part) { res[i].part.push_back((float) (p / sum)); }
        }
        return res;
    };
    const auto across = of(w, to_w), down = of(h, to_h);
    std::vector<float> low((size_t) to_w * h * 3, 0.0f), res((size_t) to_w * to_h * 3, 0.0f);
    pano_rows(h, [&](int y) {
        for (int x = 0; x < to_w; x++) {
            for (size_t k = 0; k < across[x].part.size(); k++) { for (int c = 0; c < 3; c++) { low[((size_t) y * to_w + x) * 3 + c] += across[x].part[k] * in[((size_t) y * w + across[x].from + k) * 3 + c]; } }
        }
    });
    pano_rows(to_h, [&](int y) {
        for (size_t k = 0; k < down[y].part.size(); k++) { for (int i = 0; i < 3 * to_w; i++) { res[(size_t) y * to_w * 3 + i] += down[y].part[k] * low[(size_t) (down[y].from + k) * to_w * 3 + i]; } }
    });
    return res;
}

// a picture in patches as an encoder reads them: [patches][3][p][p], normed
inline std::vector<float> pano_patches(const std::vector<float> & rgb, int w, int h, int n_across, int n_down, int p) {
    static constexpr float mean[] = { 0.485f, 0.456f, 0.406f }, spread[] = { 0.229f, 0.224f, 0.225f };
    const auto x = pano_shrunk(rgb, w, h, n_across * p, n_down * p);
    std::vector<float> res(x.size());
    for (size_t i = 0; i < res.size(); i++) {
        const size_t patch = i / (3 * p * p), c = i / (p * p) % 3, row = i / p % p, col = i % p;
        res[i] = (x[((patch / n_across * p + row) * n_across * p + patch % n_across * p + col) * 3 + c] - mean[c]) / spread[c];
    }
    return res;
}

//
// views
//

struct pano_view {
    pano_dir right, down, ahead;
    static constexpr float tan_half = 1.0f; // of the angle it sees, 90 degrees

    // where a direction lies in the view, 0 to 1 each. false: outside
    bool find(const pano_dir & d, float & u, float & v) const {
        const float z = pano_dot(d, ahead);
        if (z <= 0) { return false; }
        u = 0.5f + 0.5f * pano_dot(d, right) / (z * tan_half);
        v = 0.5f + 0.5f * pano_dot(d, down) / (z * tan_half);
        return u > 0 && u < 1 && v > 0 && v < 1;
    }
    pano_dir direction(float u, float v) const { // its part along ahead is 1
        const float x = (2 * u - 1) * tan_half, y = (2 * v - 1) * tan_half;
        return { x * right[0] + y * down[0] + ahead[0], x * right[1] + y * down[1] + ahead[1], x * right[2] + y * down[2] + ahead[2] };
    }
};

// 42 views: the corners of a solid with 20 sides and the middles of its edges
inline std::vector<pano_view> pano_views() {
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    const double corners[12][3] = { { -1, t, 0 }, { 1, t, 0 }, { -1, -t, 0 }, { 1, -t, 0 }, { 0, -1, t }, { 0, 1, t }, { 0, -1, -t }, { 0, 1, -t }, { t, 0, -1 }, { t, 0, 1 }, { -t, 0, -1 }, { -t, 0, 1 } };
    std::vector<pano_dir> all;
    for (const auto & c : corners) { all.push_back(pano_unit({ (float) c[0], (float) c[1], (float) c[2] })); }
    for (int i = 0; i < 12; i++) {
        for (int j = i + 1; j < 12; j++) {
            if (pano_dot(all[i], all[j]) > 0.4f) { all.push_back(pano_unit({ all[i][0] + all[j][0], all[i][1] + all[j][1], all[i][2] + all[j][2] })); } // neighbours have 0.447, others less than 0
        }
    }
    std::vector<pano_view> res;
    for (const auto & ahead : all) {
        const pano_dir up = std::fabs(ahead[2]) > 0.999f ? pano_dir{ 0, 1, 0 } : pano_dir{ 0, 0, 1 }, right = pano_unit(pano_cross(ahead, up));
        res.push_back({ right, pano_cross(ahead, right), ahead });
    }
    return res;
}

// pixels a side of a view of a picture this wide
inline int pano_view_side(int width) { return std::clamp(width / 4, 256, 2048) / 32 * 32; }

inline std::vector<float> pano_view_picture(const std::vector<float> & rgb, int w, int h, const pano_view & view, int side) {
    std::vector<float> res((size_t) side * side * 3);
    pano_rows(side, [&](int y) {
        for (int x = 0; x < side; x++) {
            const auto at = pano_place(pano_unit(view.direction((x + 0.5f) / side, (y + 0.5f) / side)));
            pano_read(rgb, w, h, 3, at[0] * w, at[1] * h, true, &res[((size_t) y * side + x) * 3]);
        }
    });
    return res;
}

// what the network says of a view
struct pano_seen {
    int side = 0;
    std::vector<float> logs;       // of the distance from the middle
    std::vector<uint8_t> valid;
    std::vector<pano_dir> normals; // in the directions of the picture
};

// The network gives x / z, y / z and z up to a shift along z: the shift with which the points fall where their pixels are. at: pairs u, v from the middle, 1 at the edge; xyz of the same points
inline float pano_shift(const std::vector<std::array<float, 2>> & at, const std::vector<std::array<float, 3>> & xyz) {
    if (at.size() < 2) { return 0.0f; }
    auto wrong = [&](double s) {
        double sum = 0.0;
        for (size_t i = 0; i < at.size(); i++) { for (int c = 0; c < 2; c++) { const double d = xyz[i][c] / (xyz[i][2] + s) - at[i][c]; sum += d * d; } }
        return sum;
    };
    double s = 0.0, now = wrong(s), damp = 1e-3; // Levenberg-Marquardt for one unknown
    for (int round = 0; round < 100; round++) {
        double jj = 0.0, jr = 0.0;
        for (size_t i = 0; i < at.size(); i++) {
            const double z = xyz[i][2] + s;
            for (int c = 0; c < 2; c++) { const double j = -xyz[i][c] / (z * z); jj += j * j; jr += j * (xyz[i][c] / z - at[i][c]); }
        }
        if (!(jj > 0.0)) { break; }
        const double next = s - jr / (jj * (1.0 + damp)), then = wrong(next);
        if (!(then < now)) { damp *= 10.0; if (damp > 1e12) { break; } continue; }
        const bool done = now - then < 1e-6 * now;
        s = next; now = then; damp *= 0.1;
        if (done) { break; }
    }
    return (float) s;
}

// what the network made of a view: points [n][n][3] with x / z, y / z and log z, normals in the directions of the view, there: above 0 where a surface is, and the scale of all. side: of the view
inline pano_seen pano_seen_of(std::vector<float> points, const std::vector<float> & normals, const std::vector<float> & there, int n, float scale, const pano_view & view, int side) {
    pano_seen res;
    res.side = side;
    points = pano_resize(points, n, n, 3, side, side);
    const auto turned = pano_resize(normals, n, n, 3, side, side), sure = pano_resize(there, n, n, 1, side, side);
    static constexpr int n_some = 64;
    std::vector<std::array<float, 2>> at;
    std::vector<std::array<float, 3>> xyz;
    auto place = [&](int x) { return (2 * x + 1.0f) / side - 1; };
    for (int i = 0; i < n_some * n_some; i++) {
        const int x = i % n_some * side / n_some, y = i / n_some * side / n_some;
        const size_t j = (size_t) y * side + x;
        if (sure[j] <= 0) { continue; }
        const float z = std::exp(points[3 * j + 2]);
        at.push_back({ place(x), place(y) });
        xyz.push_back({ points[3 * j] * z, points[3 * j + 1] * z, z });
    }
    const float shift = pano_shift(at, xyz);
    const size_t m = (size_t) side * side;
    res.logs.assign(m, 0.0f);
    res.valid.assign(m, 0);
    res.normals.resize(m);
    for (size_t i = 0; i < m; i++) {
        const float z = std::exp(points[3 * i + 2]) + shift, x = place((int) (i % side)), y = place((int) (i / side));
        res.valid[i] = sure[i] > 0 && z > 0;
        if (res.valid[i]) { res.logs[i] = std::log(z * scale * std::sqrt(x * x + y * y + 1)); }
        const float * k = &turned[3 * i];
        res.normals[i] = pano_unit({ k[0] * view.right[0] + k[1] * view.down[0] + k[2] * view.ahead[0], k[0] * view.right[1] + k[1] * view.down[1] + k[2] * view.ahead[1], k[0] * view.right[2] + k[1] * view.down[2] + k[2] * view.ahead[2] });
    }
    return res;
}

//
// one distance for each pixel
//

// what a view says at a direction. weight: 0 at its edge, 1 from a quarter of its side on
struct pano_said { float log = 0.0f, weight = 0.0f; bool valid = false; };
inline pano_said pano_ask(const pano_seen & s, const pano_view & view, const pano_dir & d, pano_dir * normal = nullptr) {
    pano_said res;
    float u, v;
    if (!view.find(d, u, v)) { return res; }
    const float x = std::clamp(u * s.side - 0.5f, 0.0f, (float) (s.side - 1)), y = std::clamp(v * s.side - 0.5f, 0.0f, (float) (s.side - 1));
    const int x0 = (int) x, y0 = (int) y;
    float cover = 0.0f, sum = 0.0f;
    pano_dir n = { 0, 0, 0 };
    for (int k = 0; k < 4; k++) {
        const int xx = std::min(x0 + k % 2, s.side - 1), yy = std::min(y0 + k / 2, s.side - 1);
        const float part = (k % 2 ? x - x0 : 1 - (x - x0)) * (k / 2 ? y - y0 : 1 - (y - y0));
        const size_t i = (size_t) yy * s.side + xx;
        if (!s.valid[i]) { continue; }
        cover += part;
        sum += part * s.logs[i];
        if (normal) { for (int c = 0; c < 3; c++) { n[c] += part * s.normals[i][c]; } }
    }
    if (normal) { for (int c = 0; c < 3; c++) { (*normal)[c] = n[c] / std::max(cover, 1e-3f); } }
    if (cover <= 0.5f) { return res; }
    res.valid  = true;
    res.log    = sum / cover;
    res.weight = std::clamp(std::min(std::min(u, 1 - u), std::min(v, 1 - v)) * 4.0f, 0.0f, 1.0f);
    return res;
}

// a x = b for a small matrix with full weight on its diagonal
inline std::vector<double> pano_solve(std::vector<double> a, std::vector<double> b) {
    const size_t n = b.size();
    for (size_t i = 0; i < n; i++) {
        size_t p = i;
        for (size_t r = i + 1; r < n; r++) { if (std::fabs(a[r * n + i]) > std::fabs(a[p * n + i])) { p = r; } }
        if (p != i) { std::swap_ranges(&a[p * n], &a[p * n] + n, &a[i * n]); std::swap(b[p], b[i]); }
        for (size_t r = i + 1; r < n; r++) {
            const double f = a[r * n + i] / a[i * n + i];
            for (size_t c = i; c < n; c++) { a[r * n + c] -= f * a[i * n + c]; }
            b[r] -= f * b[i];
        }
    }
    for (size_t i = n; i-- > 0;) {
        for (size_t c = i + 1; c < n; c++) { b[i] -= a[i * n + c] * b[c]; }
        b[i] /= a[i * n + i];
    }
    return b;
}

// each view has a scale of its own: a factor for each, so that they agree where they overlap. Those that do not agree at all count less
inline void pano_agree(std::vector<pano_seen> & seen, const std::vector<pano_view> & views) {
    static constexpr int w = 512, h = 256, n_rounds = 6;
    static constexpr double enough = 0.05, near_zero = 1e-3, middle = 1e3; // where a difference begins to count less; the weights of small factors and of factors with a mean of 0
    const size_t n = views.size();
    struct pair { int i, j; float d, weight; };
    std::vector<std::vector<pair>> rows(h);
    pano_rows(h, [&](int y) {
        for (int x = y % 3; x < w; x += 3) { // a third of the pixels is plenty
            const pano_dir d = pano_direction((x + 0.5) / w, (y + 0.5) / h);
            std::vector<std::pair<int, pano_said>> here;
            for (size_t i = 0; i < n; i++) { const auto s = pano_ask(seen[i], views[i], d); if (s.valid && s.weight > 0) { here.emplace_back((int) i, s); } }
            for (size_t a = 0; a < here.size(); a++) {
                for (size_t b = a + 1; b < here.size(); b++) { rows[y].push_back({ here[a].first, here[b].first, here[a].second.log - here[b].second.log, here[a].second.weight * here[b].second.weight }); }
            }
        }
    });
    size_t m = 0;
    for (const auto & r : rows) { m += r.size(); }
    if (m == 0) { return; }
    std::vector<double> scale(n, 0.0);
    for (int round = 0; round < n_rounds; round++) {
        std::vector<double> a(n * n, middle * m / n), b(n, 0.0);
        for (size_t i = 0; i < n; i++) { a[i * n + i] += near_zero * m / n; }
        for (const auto & r : rows) {
            for (const auto & p : r) {
                const double off = std::fabs(p.d + scale[p.i] - scale[p.j]), weight = round == 0 ? p.weight : p.weight * std::min(1.0, enough / std::max(off, 1e-9));
                a[p.i * n + p.i] += weight; a[p.j * n + p.j] += weight;
                a[p.i * n + p.j] -= weight; a[p.j * n + p.i] -= weight;
                b[p.i] -= weight * p.d; b[p.j] += weight * p.d;
            }
        }
        scale = pano_solve(a, b);
    }
    for (size_t i = 0; i < n; i++) { for (float & x : seen[i].logs) { x += (float) scale[i]; } }
}

// The steps from pixel to pixel that the views saw, their bends, a little of the distances themselves and the slopes that the normals say: the picture that fits them best.
struct pano_fused {
    int w = 0, h = 0, n_rounds = 0;
    std::vector<float> logs;
    std::vector<uint8_t> valid;
};

inline pano_fused pano_fuse(const std::vector<pano_seen> & seen, const std::vector<pano_view> & views, int w, bool with_normals = true) {
    static constexpr int   w_least = 256;
    static constexpr float itself = 0.1f, of_normals = 10.0f, slant = 0.15f, wall = 0.25f, edge = 0.03f; // weights; a normal across the view says nothing; normals this level belong to walls; a step this large is an edge
    const int h = w / 2;
    pano_fused res { w, h, 0, std::vector<float>((size_t) w * h, 0.0f), std::vector<uint8_t>((size_t) w * h, 0) };
    if (w > w_least) { res.logs = pano_resize(pano_fuse(seen, views, w / 2, false).logs, w / 2, h / 2, 1, w, h); }

    struct pixel { float gx = 0, gy = 0, bend = 0, log = 0, ny = 0, wx = 0, wy = 0, wb = 0, wl = 0, wn = 0; }; // what to fit, and the weights: 0 where nothing is known
    std::vector<pixel> all((size_t) w * h);
    std::vector<pano_dir> normals(with_normals ? all.size() : 0);
    auto ask = [&](size_t i, int x, int y, pano_dir * n) { return pano_ask(seen[i], views[i], pano_direction((x + 0.5) / w, (y + 0.5) / h), n); };
    pano_rows(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            pixel & p = all[(size_t) y * w + x];
            const pano_dir d = pano_direction((x + 0.5) / w, (y + 0.5) / h);
            float sx = 0, sy = 0, sb = 0, sl = 0;
            pano_dir n = { 0, 0, 0 };
            for (size_t i = 0; i < views.size(); i++) {
                float u, v;
                if (!views[i].find(d, u, v)) { continue; }
                pano_dir one;
                const auto here = ask(i, x, y, with_normals ? &one : nullptr);
                if (!here.valid) { continue; }
                res.valid[(size_t) y * w + x] = 1;
                if (here.weight <= 0) { continue; }
                const auto right = ask(i, (x + 1) % w, y, nullptr), left = ask(i, (x + w - 1) % w, y, nullptr), below = y + 1 < h ? ask(i, x, y + 1, nullptr) : here, above = y > 0 ? ask(i, x, y - 1, nullptr) : here;
                const float a = std::min(here.weight, right.weight), b = y + 1 < h ? std::min(here.weight, below.weight) : 0.0f, c = std::min({ here.weight, right.weight, left.weight, above.weight, below.weight });
                p.gx += a * (here.log - right.log); sx += a;
                p.gy += b * (here.log - below.log); sy += b;
                p.bend += c * (above.log + below.log + left.log + right.log - 4 * here.log); sb += c;
                p.log += here.weight * here.log; sl += here.weight;
                if (with_normals) { for (int k = 0; k < 3; k++) { n[k] += here.weight * one[k]; } }
            }
            p.gx /= std::max(sx, 1e-3f); p.gy /= std::max(sy, 1e-3f); p.bend /= std::max(sb, 1e-3f); p.log /= std::max(sl, 1e-6f);
            p.wx = sx > 0; p.wy = sy > 0; p.wb = sb > 0; p.wl = sl > 0 ? itself : 0.0f;
            if (with_normals && sl > 0) { normals[(size_t) y * w + x] = pano_unit(n, 1e-8f); }
        }
    });
    if (with_normals) {
        struct slope { float dy = 0, sure = 0; bool level = false; };
        auto of = [&](int x, int y) {
            slope s;
            pano_dir n = normals[(size_t) y * w + x];
            if (pano_dot(n, n) < 0.25f) { return s; }
            s.level = std::fabs(n[2]) > wall;
            if (!s.level) { n[2] = 0; n = pano_unit(n); } // a wall stands upright
            const double turn = (1.0 - (x + 0.5) / w) * 2.0 * PANO_PI, down = (y + 0.5) / h * PANO_PI;
            const float along = pano_dot(n, pano_direction((x + 0.5) / w, (y + 0.5) / h));
            if (std::fabs(along) <= slant) { return s; }
            const pano_dir step = { (float) (PANO_PI * std::cos(down) * std::cos(turn)), (float) (PANO_PI * std::cos(down) * std::sin(turn)), (float) (-PANO_PI * std::sin(down)) };
            s.dy = pano_dot(n, step) / along / h;
            s.sure = std::fabs(along);
            return s;
        };
        pano_rows(h - 1, [&](int y) {
            for (int x = 0; x < w; x++) {
                pixel & p = all[(size_t) y * w + x];
                const slope a = of(x, y), b = of(x, y + 1);
                if (p.wy == 0 || std::fabs(p.gy) > edge || a.level || b.level) { continue; }
                p.ny = (a.dy + b.dy) / 2;
                p.wn = std::min(a.sure, b.sure) * of_normals;
            }
        });
    }
    std::vector<pano_dir>().swap(normals);

    // least squares by conjugate gradients. A row of the system reads a pixel and those around it, so what goes back to a pixel is read from the rows around it
    struct row { float x, y, b, l, n; };
    using rows = std::vector<row>;
    const size_t n = all.size();
    auto sum = [&](auto && f) {
        std::vector<double> part(h, 0.0);
        pano_rows(h, [&](int y) { double s = 0.0; for (int x = 0; x < w; x++) { s += f((size_t) y * w + x); } part[y] = s; });
        return std::accumulate(part.begin(), part.end(), 0.0);
    };
    auto forth = [&](const std::vector<float> & v, rows & out) {
        pano_rows(h, [&](int y) {
            for (int x = 0; x < w; x++) {
                const size_t i = (size_t) y * w + x, right = x + 1 < w ? i + 1 : i + 1 - w, left = x > 0 ? i - 1 : i - 1 + w, below = y + 1 < h ? i + w : i, above = y > 0 ? i - w : i;
                const pixel & p = all[i];
                out[i] = { p.wx * (v[i] - v[right]), p.wy * (v[i] - v[below]), p.wb * (v[above] + v[below] + v[left] + v[right] - 4 * v[i]), p.wl * v[i], p.wn * (v[i] - v[below]) };
            }
        });
    };
    auto back = [&](const rows & r, std::vector<float> & out) {
        pano_rows(h, [&](int y) {
            for (int x = 0; x < w; x++) {
                const size_t i = (size_t) y * w + x, right = x + 1 < w ? i + 1 : i + 1 - w, left = x > 0 ? i - 1 : i - 1 + w;
                auto bend = [&](size_t j) { return all[j].wb * r[j].b; };
                float s = all[i].wx * r[i].x - all[left].wx * r[left].x + all[i].wy * r[i].y + all[i].wn * r[i].n + all[i].wl * r[i].l + bend(left) + bend(right) - 4 * bend(i);
                s += y > 0     ? bend(i - w) - all[i - w].wy * r[i - w].y - all[i - w].wn * r[i - w].n : bend(i);
                s += y + 1 < h ? bend(i + w) : bend(i); // the first and the last row read themselves
                out[i] = s;
            }
        });
    };
    auto size_of = [&](const rows & r) { return sum([&](size_t i) { return (double) r[i].x * r[i].x + (double) r[i].y * r[i].y + (double) r[i].b * r[i].b + (double) r[i].l * r[i].l + (double) r[i].n * r[i].n; }); };
    rows left(n), way_rows(n);
    std::vector<float> slope(n), way;
    forth(res.logs, left);
    pano_rows(h, [&](int y) {
        for (size_t i = (size_t) y * w; i < (size_t) (y + 1) * w; i++) {
            const pixel & p = all[i];
            left[i] = { p.wx * p.gx - left[i].x, p.wy * p.gy - left[i].y, p.wb * p.bend - left[i].b, p.wl * p.log - left[i].l, p.wn * p.ny - left[i].n };
        }
    });
    back(left, slope);
    way = slope;
    double now = sum([&](size_t i) { return (double) slope[i] * slope[i]; });
    const double enough = 1e-10 * now; // suspect: the slope 1e5 times smaller than at the start
    for (; now > enough && res.n_rounds < 2000; res.n_rounds++) {
        forth(way, way_rows);
        const double length = size_of(way_rows);
        if (!(length > 0.0)) { break; }
        const float step = (float) (now / length);
        pano_rows(h, [&](int y) {
            for (size_t i = (size_t) y * w; i < (size_t) (y + 1) * w; i++) {
                res.logs[i] += step * way[i];
                left[i].x -= step * way_rows[i].x; left[i].y -= step * way_rows[i].y; left[i].b -= step * way_rows[i].b; left[i].l -= step * way_rows[i].l; left[i].n -= step * way_rows[i].n;
            }
        });
        back(left, slope);
        const double then = sum([&](size_t i) { return (double) slope[i] * slope[i]; });
        const float keep = (float) (then / now);
        now = then;
        pano_rows(h, [&](int y) { for (size_t i = (size_t) y * w; i < (size_t) (y + 1) * w; i++) { way[i] = slope[i] + keep * way[i]; } });
    }
    return res;
}

//
// the sky
//

// sure: 0 to 1, how sure the network is that a surface is there. below: from here on it is sky. A small spot is sky only when some of it is surely no surface, or when it is beside sky
inline std::vector<uint8_t> pano_sky(const std::vector<float> & sure, int w, int h, float below = 0.2f) {
    static constexpr float surely = 0.1f, large = 0.0005f; // of a spot: its lowest value, its part of the picture
    const int beside = std::max(1, 8 * w / 4096);          // pixels
    std::vector<int32_t> spot(sure.size(), -1);
    std::vector<uint8_t> keep, res(sure.size(), 0);
    std::vector<int32_t> stack;
    for (size_t i = 0; i < sure.size(); i++) {
        if (spot[i] >= 0 || !(sure[i] < below)) { continue; }
        const int32_t id = (int32_t) keep.size();
        size_t n = 0;
        float least = 1.0f;
        stack.assign(1, (int32_t) i);
        spot[i] = id;
        while (!stack.empty()) {
            const int32_t j = stack.back();
            stack.pop_back();
            n++;
            least = std::min(least, sure[j]);
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    const int x = j % w + dx, y = j / w + dy;
                    if (x < 0 || x >= w || y < 0 || y >= h) { continue; }
                    const size_t k = (size_t) y * w + x;
                    if (spot[k] < 0 && sure[k] < below) { spot[k] = id; stack.push_back((int32_t) k); }
                }
            }
        }
        keep.push_back(least < surely || n >= large * sure.size());
    }
    std::vector<uint8_t> also = keep;
    for (size_t i = 0; i < sure.size(); i++) { // a spot that is out looks around for one that is in
        if (spot[i] < 0 || also[spot[i]]) { continue; }
        const int x = (int) (i % w), y = (int) (i / w);
        for (int yy = std::max(0, y - beside); yy <= std::min(h - 1, y + beside) && !also[spot[i]]; yy++) {
            for (int xx = std::max(0, x - beside); xx <= std::min(w - 1, x + beside); xx++) {
                const int32_t other = spot[(size_t) yy * w + xx];
                if (other >= 0 && keep[other] && (xx - x) * (xx - x) + (yy - y) * (yy - y) <= beside * beside) { also[spot[i]] = 1; break; }
            }
        }
    }
    for (size_t i = 0; i < sure.size(); i++) { res[i] = spot[i] >= 0 && also[spot[i]]; }
    return res;
}

// the picture with its poles at the horizon: straight up and down are hard to see in a panorama. back: a map of the turned picture in the places of the first one
inline std::vector<float> pano_turned(const std::vector<float> & in, int w, int h, int n_values, bool back) {
    std::vector<float> res(in.size());
    pano_rows(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            const pano_dir d = pano_direction((x + 0.5) / w, (y + 0.5) / h);
            const auto at = pano_place(back ? pano_dir{ d[0], -d[2], d[1] } : pano_dir{ d[0], d[2], -d[1] });
            pano_read(in, w, h, n_values, at[0] * w, at[1] * h, true, &res[((size_t) y * w + x) * n_values]);
        }
    });
    return res;
}

// how much the turned picture counts at a row: from 72 degrees below the horizon on, alone from 80
inline float pano_turned_part(int y, int h) {
    const double down = -std::cos((y + 0.5) / h * PANO_PI), from = std::sin(72.0 / 180.0 * PANO_PI), all = std::sin(80.0 / 180.0 * PANO_PI);
    return (float) std::clamp((down - from) / (all - from), 0.0, 1.0);
}

//
// Gaussians
//

struct pano_scene {
    int w = 0, h = 0;
    std::vector<float> rgb;       // [w * h][3], 0 to 1
    std::vector<float> distance;  // 0: nothing is known
    std::vector<uint8_t> sky;
};

// sky: of the same size as the picture
inline pano_scene pano_scene_of(const std::vector<float> & rgb, const pano_fused & f, const std::vector<uint8_t> & sky) {
    static constexpr float too_far = 30.0f; // times what nearly all pixels are below: it is sky
    pano_scene s { f.w, f.h, rgb, std::vector<float>(f.logs.size(), 0.0f), sky };
    std::vector<float> some;
    for (size_t i = 0; i < f.logs.size(); i++) {
        if (!f.valid[i] || sky[i] || !std::isfinite(f.logs[i])) { continue; }
        s.distance[i] = std::exp(f.logs[i]);
        if (i % 7 == 0) { some.push_back(s.distance[i]); }
    }
    if (some.empty()) { return s; }
    auto place = some.begin() + (size_t) (0.999 * (some.size() - 1));
    std::nth_element(some.begin(), place, some.end());
    const float most = too_far * *place;
    for (size_t i = 0; i < s.distance.size(); i++) { if (s.distance[i] > most) { s.distance[i] = 0.0f; s.sky[i] = 1; } }
    // below the feet a row is one place: the lowest rows go over to their mean
    const int band = s.h / 20;
    for (int i = 0; i < band; i++) {
        float * row = &s.distance[(size_t) (s.h - 1 - i) * s.w];
        std::vector<float> known;
        for (int x = 0; x < s.w; x++) { if (row[x] > 0) { known.push_back(row[x]); } }
        if (known.empty()) { continue; }
        std::sort(known.begin(), known.end());
        const float a = known[known.size() / 4], b = known[known.size() * 3 / 4], least = a - 1.5f * (b - a), most_here = b + 1.5f * (b - a), part = (float) (band - i) / band;
        double sum = 0.0;
        size_t n = 0;
        for (float x : known) { if (x >= least && x <= most_here) { sum += x; n++; } }
        for (int x = 0; x < s.w; x++) { if (row[x] > 0) { row[x] = (1 - part) * row[x] + part * (float) (sum / n); } }
    }
    return s;
}

// a distance for the sky, behind all that is around it, and for holes, between what is around them. false: nothing is known at all
inline bool pano_complete(pano_scene & s) {
    if (std::all_of(s.distance.begin(), s.distance.end(), [](float x) { return x > 0; })) { return true; }
    const int w = std::min(512, s.w), h = std::min(256, s.h);
    const size_t n = (size_t) w * h;
    std::vector<float> logs(n, 0.0f), sky(n, 0.0f);
    std::vector<uint8_t> known(n, 0);
    pano_rows(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            size_t m = 0, all = 0, of_sky = 0;
            double sum = 0.0;
            for (int yy = y * s.h / h; yy < ((y + 1) * s.h + h - 1) / h; yy++) {
                for (int xx = x * s.w / w; xx < ((x + 1) * s.w + w - 1) / w; xx++) {
                    const size_t i = (size_t) yy * s.w + xx;
                    all++;
                    of_sky += s.sky[i];
                    if (s.distance[i] > 0) { m++; sum += std::log(s.distance[i]); }
                }
            }
            const size_t i = (size_t) y * w + x;
            known[i] = m > 0;
            logs[i]  = m > 0 ? (float) (sum / m) : 0.0f;
            sky[i]   = (float) of_sky / all;
        }
    });
    std::vector<float> some;
    for (size_t i = 0; i < n; i++) { if (known[i]) { some.push_back(logs[i]); } }
    if (some.empty()) { return false; }
    auto at = [&](int y, int x) { return (size_t) y * w + (x + w) % w; };
    auto blur = [&](const std::vector<float> & v) {
        std::vector<float> a(n), b(n);
        for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) { a[at(y, x)] = (v[at(y, x)] + v[at(y, x - 1)] + v[at(y, x + 1)]) / 3; } }
        for (int y = 0; y < h; y++) { for (int x = 0; x < w; x++) { b[at(y, x)] = (a[at(std::max(y - 1, 0), x)] + a[at(y, x)] + a[at(std::min(y + 1, h - 1), x)]) / 3; } }
        return b;
    };
    if (std::any_of(sky.begin(), sky.end(), [](float x) { return x > 0; })) {
        static constexpr float slope = 0.05f; // the sky goes back by this much of the logarithm with each pixel away from what stands before it
        std::sort(some.begin(), some.end());
        const float highest = some[(size_t) (0.99 * (some.size() - 1))] + std::log(7.0f);
        std::vector<float> cone(n);
        for (size_t i = 0; i < n; i++) { cone[i] = std::min(highest, known[i] ? logs[i] + std::log(1.02f) : highest); }
        auto spread = [&](std::vector<float> & v) { // the least of all others plus the way to them: twice over all rows and round them
            for (int round = 0; round < 2; round++) {
                for (int y = 1; y < h; y++) { for (int x = 0; x < w; x++) { v[at(y, x)] = std::min(v[at(y, x)], v[at(y - 1, x)] + slope); } }
                for (int y = h - 2; y >= 0; y--) { for (int x = 0; x < w; x++) { v[at(y, x)] = std::min(v[at(y, x)], v[at(y + 1, x)] + slope); } }
                for (int y : { 0, h - 1 }) { std::fill_n(v.begin() + at(y, 0), w, *std::min_element(v.begin() + at(y, 0), v.begin() + at(y, 0) + w)); } // a pole is one place
                for (int y = 0; y < h; y++) {
                    const float step = slope * (float) std::sin((y + 0.5) * PANO_PI / h) * 2 * h / w;
                    for (int x = 1; x < 2 * w; x++) { v[at(y, x % w)] = std::min(v[at(y, x % w)], v[at(y, x % w - 1)] + step); }
                    for (int x = 2 * w - 1; x > 0; x--) { v[at(y, x % w)] = std::min(v[at(y, x % w)], v[at(y, x % w + 1)] + step); }
                }
            }
        };
        spread(cone);
        for (int i = 0; i < 3; i++) { cone = blur(cone); }
        spread(cone);
        sky = blur(sky);
        for (size_t i = 0; i < n; i++) { if (sky[i] > 0) { logs[i] = cone[i]; known[i] = 1; } }
    }
    // holes: from a picture of half the size, then the mean of the four around, a few times
    const std::function<void(std::vector<float> &, const std::vector<uint8_t> &, int, int)> fill = [&](std::vector<float> & v, const std::vector<uint8_t> & fixed, int ww, int hh) {
        if (std::all_of(fixed.begin(), fixed.end(), [](uint8_t x) { return x != 0; }) || (ww == 1 && hh == 1)) { return; }
        const int w2 = (ww + 1) / 2, h2 = (hh + 1) / 2;
        std::vector<float> half((size_t) w2 * h2, 0.0f), count(half.size(), 0.0f);
        std::vector<uint8_t> there(half.size(), 0);
        for (int y = 0; y < hh; y++) { for (int x = 0; x < ww; x++) { const size_t i = (size_t) y * ww + x, j = (size_t) (y / 2) * w2 + x / 2; if (fixed[i]) { half[j] += v[i]; count[j]++; there[j] = 1; } } }
        for (size_t i = 0; i < half.size(); i++) { if (there[i]) { half[i] /= count[i]; } }
        fill(half, there, w2, h2);
        const auto guess = pano_resize(half, w2, h2, 1, ww, hh, true);
        for (size_t i = 0; i < v.size(); i++) { if (!fixed[i]) { v[i] = guess[i]; } }
        for (int round = 0; round < 12; round++) {
            const auto was = v;
            for (int y = 0; y < hh; y++) {
                for (int x = 0; x < ww; x++) {
                    const size_t i = (size_t) y * ww + x;
                    if (!fixed[i]) { v[i] = (was[(size_t) y * ww + (x + 1) % ww] + was[(size_t) y * ww + (x + ww - 1) % ww] + was[(size_t) std::max(y - 1, 0) * ww + x] + was[(size_t) std::min(y + 1, hh - 1) * ww + x]) / 4; }
                }
            }
        }
    };
    fill(logs, known, w, h);
    const auto all = pano_resize(logs, w, h, 1, s.w, s.h, true);
    for (size_t i = 0; i < all.size(); i++) { if (!(s.distance[i] > 0)) { s.distance[i] = std::exp(all[i]); } }
    return true;
}

// x, y, z are the columns
inline std::array<float, 4> pano_turn(const pano_dir & x, const pano_dir & y, const pano_dir & z) {
    const float real = 1 + x[0] + y[1] + z[2], a = 1 + x[0] - y[1] - z[2], b = 1 - x[0] + y[1] - z[2], c = 1 - x[0] - y[1] + z[2], most = std::max({ real, a, b, c });
    std::array<float, 4> q;
    if (most == real)   { q = { real, y[2] - z[1], z[0] - x[2], x[1] - y[0] }; }
    else if (most == a) { q = { y[2] - z[1], a, y[0] + x[1], z[0] + x[2] }; }
    else if (most == b) { q = { z[0] - x[2], y[0] + x[1], b, z[1] + y[2] }; }
    else                { q = { x[1] - y[0], z[0] + x[2], z[1] + y[2], c }; }
    const float len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (float & v : q) { v /= len; }
    return q;
}

// the main axes of a small symmetric matrix by turning two of them at a time: the columns of v, and how long they are in d
inline void pano_axes(double (& m)[3][3], double (& v)[3][3], double (& d)[3]) {
    for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) { v[i][j] = i == j; } }
    for (int round = 0; round < 12; round++) {
        if (std::fabs(m[0][1]) + std::fabs(m[0][2]) + std::fabs(m[1][2]) <= 1e-14 * (m[0][0] + m[1][1] + m[2][2])) { break; }
        for (int p = 0; p < 2; p++) {
            for (int q = p + 1; q < 3; q++) {
                if (m[p][q] == 0.0) { continue; }
                const double t0 = (m[q][q] - m[p][p]) / (2 * m[p][q]), t = (t0 >= 0 ? 1.0 : -1.0) / (std::fabs(t0) + std::sqrt(t0 * t0 + 1)), c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < 3; k++) { const double a = m[k][p], b = m[k][q]; m[k][p] = c * a - s * b; m[k][q] = s * a + c * b; }
                for (int k = 0; k < 3; k++) { const double a = m[p][k], b = m[q][k]; m[p][k] = c * a - s * b; m[q][k] = s * a + c * b; }
                for (int k = 0; k < 3; k++) { const double a = v[k][p], b = v[k][q]; v[k][p] = c * a - s * b; v[k][q] = s * a + c * b; }
            }
        }
    }
    for (int i = 0; i < 3; i++) { d[i] = m[i][i]; }
}

// The scene on the six sides of a cube: a flat disc for each sample, as wide as the space it covers, lying on its surface. Beside a step in the distance it grows along the way one looks and
// lets more through, and some more stand in the gap, so that a small move shows no slit. n_most: about this many
inline splats_fork pano_splats(pano_scene s, size_t n_most = 1999396) {
    splats_fork res;
    if (!pano_complete(s)) { return res; }
    static constexpr float reach = 1.02041f, no_colour = 0.28209479177387814f; // half a side of the cube, a little more than 1 so that they overlap; the first of the waves of a colour
    const int side = (int) std::ceil(std::sqrt(n_most / 6.0));
    const float texel = 2 * reach / side;
    const size_t n = (size_t) 6 * side * side, face = (size_t) side * side;
    std::vector<pano_dir> rays(n);
    std::vector<float> radius(n), rgb(3 * n), jump(n);
    std::vector<uint8_t> sky(n);
    pano_rows(6 * side, [&](int line) {
        const int f = line / side, y = line % side;
        for (int x = 0; x < side; x++) {
            const size_t i = (size_t) line * side + x;
            const pano_dir l = pano_unit({ (x - (side - 1) / 2.0f) * texel, (y - (side - 1) / 2.0f) * texel, 1.0f });
            const float r = l[0], d = l[1], a = l[2];
            const pano_dir all[6] = { { r, d, a }, { a, d, -r }, { -r, d, -a }, { -a, d, r }, { r, -a, d }, { r, a, -d } };
            rays[i] = all[f];
            double u = 0.5 + std::atan2((double) rays[i][0], (double) rays[i][2]) / (2 * PANO_PI);
            u -= std::floor(u);
            const float col = (float) (u * s.w), row = (float) (std::acos(std::clamp(-(double) rays[i][1], -1.0, 1.0)) * s.h / PANO_PI);
            const size_t from = (size_t) std::min((int) row, s.h - 1) * s.w + (int) col % s.w;
            radius[i] = s.distance[from];
            sky[i]    = s.sky[from];
            pano_read(s.rgb, s.w, s.h, 3, col, row, true, &rgb[3 * i]);
        }
    });
    auto point = [&](size_t i) { return pano_dir{ rays[i][0] * radius[i], rays[i][1] * radius[i], rays[i][2] * radius[i] }; };
    auto minus = [](const pano_dir & a, const pano_dir & b) { return pano_dir{ a[0] - b[0], a[1] - b[1], a[2] - b[2] }; };
    // from a sample to the next one along its row or column, on the side where the distance changes less. step: how much it changes on the other side
    auto along = [&](size_t i, int at, size_t next, float & step) {
        const bool first = at == 0, last = at == side - 1;
        const size_t a = first ? i : i - next, b = last ? i : i + next;
        const float back = std::fabs(std::log(radius[i] / radius[a])), ahead = std::fabs(std::log(radius[b] / radius[i]));
        step = std::max(back, ahead);
        bool use_ahead = first || (!last && ahead <= back);
        if (!first && !last && sky[i] && sky[a] != sky[b]) { use_ahead = sky[b]; }
        if (sky[i] && !(!first && sky[a]) && !(!last && sky[b])) { // sky alone: as if all were at its distance
            const pano_dir d = last ? minus(rays[i], rays[a]) : minus(rays[b], rays[i]);
            return pano_dir{ d[0] * radius[i], d[1] * radius[i], d[2] * radius[i] };
        }
        return use_ahead ? minus(point(b), point(i)) : minus(point(i), point(a));
    };
    std::vector<std::array<float, 3>> sizes(n);
    std::vector<std::array<float, 4>> turns(n);
    std::vector<float> seen(n);
    pano_rows(6 * side, [&](int line) {
        for (int x = 0; x < side; x++) {
            const size_t i = (size_t) line * side + x;
            float ju, jv;
            const pano_dir across = along(i, x, 1, ju), down = along(i, line % side, side, jv);
            jump[i] = std::max(ju, jv);
            pano_dir normal = pano_unit(pano_cross(across, down));
            if (pano_dot(normal, rays[i]) > 0) { for (float & v : normal) { v = -v; } }
            const pano_dir one = pano_unit(across), two = pano_cross(normal, one);
            const float foot = radius[i] * texel, most = sky[i] ? std::numeric_limits<float>::infinity() : std::clamp(6 - 10 * jump[i], 2.0f, 5.0f) * foot;
            auto size = [&](float v) { return std::min(std::max(0.8f * v, 0.3f * foot), most); };
            sizes[i] = { size(std::sqrt(pano_dot(across, across))), size(std::fabs(pano_dot(down, two))), 1e-4f * radius[i] };
            seen[i]  = sky[i] ? 0.95f : 1.0f;
            if (!(jump[i] > 0.01f) || sky[i]) { turns[i] = pano_turn(one, two, normal); continue; }
            const float needle = std::min(5.0f, 0.5f + 10 * std::pow(jump[i], 0.6f));
            const pano_dir axes[4] = { one, two, normal, rays[i] };
            const float lengths[4] = { sizes[i][0], sizes[i][1], sizes[i][2], needle * foot };
            double m[3][3] = {}, v[3][3], d[3];
            for (int k = 0; k < 4; k++) { for (int a = 0; a < 3; a++) { for (int b = 0; b < 3; b++) { m[a][b] += (double) axes[k][a] * axes[k][b] * lengths[k] * lengths[k]; } } }
            pano_axes(m, v, d);
            auto column = [&](int k) { return pano_dir{ (float) v[0][k], (float) v[1][k], (float) v[2][k] }; };
            turns[i] = pano_turn(pano_cross(column(1), column(2)), column(1), column(2));
            for (int k = 0; k < 3; k++) { sizes[i][k] = (float) std::sqrt(std::max(d[k], 1e-16)); }
            seen[i] = 1 / (1 + std::pow(needle / 5, 1.5f));
        }
    });

    auto add = [&](const pano_dir & at, const std::array<float, 3> & size, const std::array<float, 4> & turn, float opacity, const float * colour) {
        res.places.insert(res.places.end(), at.begin(), at.end());
        for (float v : size) { res.sizes.push_back(std::log(v)); }
        res.turns.insert(res.turns.end(), turn.begin(), turn.end());
        opacity = std::clamp(opacity, 1e-6f, 1 - 1e-6f);
        res.opacity.push_back(std::log(opacity / (1 - opacity)));
        for (int c = 0; c < 3; c++) { res.colours.push_back((colour[c] - 0.5f) / no_colour); }
        res.n++;
    };
    for (size_t i = 0; i < n; i++) { add(point(i), sizes[i], turns[i], seen[i], &rgb[3 * i]); }

    std::vector<size_t> gaps;
    for (size_t i = 0; i < n; i++) { if (jump[i] > 0.05f && !sky[i]) { gaps.push_back(i); } }
    const size_t n_more = std::min((size_t) (0.004 * n_most), gaps.size() / 2);
    for (size_t k = 0; k < n_more; k++) {
        const size_t i = gaps[(2 * k + 1) * gaps.size() / (2 * n_more)], first = i / face * face;
        const int x = (int) (i % side), y = (int) ((i - first) / side);
        size_t other = i;
        float most = -1.0f;
        for (size_t j : { y > 0 ? i - side : i, y + 1 < side ? i + side : i, x > 0 ? i - 1 : i, x + 1 < side ? i + 1 : i }) {
            const float step = std::fabs(std::log(radius[j] / radius[i]));
            if (step > most) { most = step; other = j; }
        }
        bool sky_beside = false;
        for (int dy = -1; dy <= 1; dy++) { for (int dx = -1; dx <= 1; dx++) { if (y + dy >= 0 && y + dy < side && x + dx >= 0 && x + dx < side) { sky_beside |= sky[i + dy * side + dx] != 0; } } }
        const float gap = radius[other] - radius[i], limit = (sky_beside ? 0.3f : 2.0f) * radius[i], cut = std::clamp(gap, -limit, limit), middle = radius[i] + 0.5f * cut, foot = middle * texel;
        const pano_dir & ray = rays[i];
        int least = 0;
        for (int c = 1; c < 3; c++) { if (std::fabs(ray[c]) < std::fabs(ray[least])) { least = c; } }
        pano_dir up = { 0, 0, 0 };
        up[least] = 1;
        const pano_dir beside = pano_unit(pano_cross(ray, up));
        add({ ray[0] * middle, ray[1] * middle, ray[2] * middle }, { std::max(0.4f * std::fabs(cut), 0.5f * foot), 4 * foot, 4 * foot }, pano_turn(ray, beside, pano_cross(ray, beside)), 0.2f, &rgb[3 * (gap > 0 ? other : i)]);
    }
    return res;
}

// from y down and z ahead to y up and z towards the one who looks, as viewers have it: half a turn around x
inline void pano_upright(splats_fork & s) {
    for (size_t i = 0; i < s.n; i++) {
        float * p = &s.places[3 * i], * t = &s.turns[4 * i];
        p[1] = -p[1]; p[2] = -p[2];
        const float w = t[0], x = t[1], y = t[2], z = t[3];
        t[0] = -x; t[1] = w; t[2] = -z; t[3] = y;
    }
}
