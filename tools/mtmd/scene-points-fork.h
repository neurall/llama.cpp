#pragma once

// The points of a scene: pictures with a distance for each pixel and the cameras that took them, put into one cube and dealt out to its cells.

#include "voxel-mesh-fork.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

struct scene_points {
    std::vector<std::array<float, 3>> at; // where the first camera stands is 0, x points right, y down, z ahead
    std::vector<float> sure;              // 1 or more
    std::vector<std::array<float, 3>> rgb;
};

// how a picture was taken: a shift, a turn (x y z w) and the angles it sees down and across, as the network says them
using scene_camera = std::array<float, 9>;

inline std::array<double, 9> scene_turn(const scene_camera & c) {
    const double i = c[3], j = c[4], k = c[5], r = c[6], s = 2.0 / std::max(1e-12, i * i + j * j + k * k + r * r);
    return { 1 - s * (j * j + k * k), s * (i * j - k * r), s * (i * k + j * r), s * (i * j + k * r), 1 - s * (i * i + k * k), s * (j * k - i * r), s * (i * k - j * r), s * (j * k + i * r), 1 - s * (i * i + j * j) };
}

// adds the pixels of one picture that the network is sure of. first: the camera whose place is 0
inline void scene_add(scene_points & to, const std::vector<float> & depth, const std::vector<float> & sure, const std::vector<float> & rgb, int w, int h, const scene_camera & camera, const scene_camera & first, float least = 2.0f) {
    const auto turn = scene_turn(camera), turn_0 = scene_turn(first);
    const double fx = w / 2.0 / std::tan(camera[8] / 2.0), fy = h / 2.0 / std::tan(camera[7] / 2.0);
    for (int i = 0; i < w * h; i++) {
        if (!(sure[i] > least) || !std::isfinite(sure[i]) || !std::isfinite(depth[i])) { continue; }
        const double d = depth[i], seen[3] = { (i % w - w / 2.0) * d / fx - camera[0], (i / w - h / 2.0) * d / fy - camera[1], d - camera[2] };
        std::array<float, 3> p;
        double all[3];
        for (int c = 0; c < 3; c++) { all[c] = turn[c] * seen[0] + turn[3 + c] * seen[1] + turn[6 + c] * seen[2]; }
        for (int c = 0; c < 3; c++) { p[c] = (float) (turn_0[3 * c] * all[0] + turn_0[3 * c + 1] * all[1] + turn_0[3 * c + 2] * all[2] + first[c]); }
        to.at.push_back(p);
        to.sure.push_back(sure[i]);
        to.rgb.push_back({ rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2] });
    }
}

struct scene_cube { std::array<float, 3> from; float side; };

inline scene_cube scene_cube_of(const scene_points & p) {
    std::array<float, 3> low = p.at.at(0), high = low;
    for (const auto & a : p.at) { for (int c = 0; c < 3; c++) { low[c] = std::min(low[c], a[c]); high[c] = std::max(high[c], a[c]); } }
    scene_cube res;
    res.side = std::max({ high[0] - low[0], high[1] - low[1], high[2] - low[2] }) * 1.04f; // the network learned with 2 % more at each end
    for (int c = 0; c < 3; c++) { res.from[c] = 0.5f * (low[c] + high[c] - res.side); }
    return res;
}

// the points in each cell of a grid of n a side, x first and z fastest. Of too many those stay that lie far from each other
inline std::vector<std::vector<int32_t>> scene_cells(const scene_points & p, const scene_cube & cube, int n, size_t n_most = 1024) {
    std::vector<std::vector<int32_t>> res((size_t) n * n * n);
    for (size_t i = 0; i < p.at.size(); i++) {
        int64_t cell = 0;
        bool in = true;
        for (int c = 0; c < 3; c++) {
            const float at = std::floor((p.at[i][c] - cube.from[c]) / cube.side * n);
            in = in && at >= 0 && at < n;
            cell = cell * n + (int64_t) at;
        }
        if (in) { res[cell].push_back((int32_t) i); }
    }
    static constexpr size_t n_looked = 16384; // so many of a cell are compared
    voxel_threads(res.size(), [&](size_t from, size_t to) {
        for (size_t cell = from; cell < to; cell++) {
            auto & all = res[cell];
            if (all.size() <= n_most) { continue; }
            uint64_t draw = cell + 1; // the same choice each time
            for (size_t i = 0; i < std::min(n_looked, all.size() - 1); i++) {
                draw = draw * 6364136223846793005ull + 1442695040888963407ull;
                std::swap(all[i], all[i + (draw >> 33) % (all.size() - i)]);
            }
            if (all.size() > n_looked) { all.resize(n_looked); }
            std::vector<float> apart(all.size(), INFINITY);
            std::vector<int32_t> stay;
            size_t next = 0;
            while (stay.size() < n_most) {
                stay.push_back(all[next]);
                const auto a = p.at[all[next]];
                size_t best = 0;
                for (size_t i = 0; i < all.size(); i++) {
                    const auto & b = p.at[all[i]];
                    const float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
                    apart[i] = std::min(apart[i], x * x + y * y + z * z);
                    if (apart[i] > apart[best]) { best = i; }
                }
                next = best;
            }
            all = std::move(stay);
        }
    });
    return res;
}

static constexpr int SCENE_POINT_VALUES = 31, SCENE_CELL_VALUES = 99;

// what the network reads of a point: its colour, how sure it is, its place in the cube from -1 to 1 and waves of the place, the longest as long as the cube
inline void scene_point_row(const scene_points & p, const scene_cube & cube, int n, int32_t i, float * row) {
    static constexpr int n_waves = 4;
    static constexpr double pi = 3.14159265358979323846;
    for (int c = 0; c < 3; c++) { row[c] = std::clamp(p.rgb[i][c], 0.0f, 1.0f); }
    const float sure = std::log(std::max(1.0f, p.sure[i]));
    row[3] = sure / (1 + sure);
    const double slow = std::log(std::min(pi, 2 * pi / n)), fast = std::log(pi);
    for (int c = 0; c < 3; c++) {
        const float at = 2 * (p.at[i][c] - cube.from[c]) / cube.side - 1;
        row[4 + c] = at;
        for (int k = 0; k < n_waves; k++) {
            const double angle = at * (n / 2.0) * std::exp(slow + (fast - slow) * k / (n_waves - 1));
            row[7 + c * n_waves + k]                = (float) std::sin(angle);
            row[7 + (3 + c) * n_waves + k]          = (float) std::cos(angle);
        }
    }
}

// what asks for the points of a cell: its middle and waves of it
inline void scene_cell_row(int n, const std::array<int32_t, 3> & at, float * row) {
    static constexpr int n_waves = 16;
    for (int c = 0; c < 3; c++) {
        const float x = 2 * (at[c] + 0.5f) / n - 1;
        row[c] = x;
        for (int k = 0; k < n_waves; k++) {
            row[3 + c * n_waves + k]       = std::sin(x * (float) (1 << k));
            row[3 + (3 + c) * n_waves + k] = std::cos(x * (float) (1 << k));
        }
    }
}
