#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// 3D objects as voxels that lie near a surface, and the mesh made of them. A network works on the rows of these voxels; which rows are neighbours is found here.

using voxel = std::array<int32_t, 3>;

// the row of a voxel, -1: there is none
struct voxel_index {
    explicit voxel_index(const std::vector<voxel> & at) : at(at) {
        size_t n = 16;
        while (n < 2 * at.size()) { n *= 2; }
        slots.assign(n, -1);
        for (size_t i = 0; i < at.size(); i++) {
            size_t s = slot(at[i]);
            while (slots[s] >= 0) { s = (s + 1) & (n - 1); }
            slots[s] = (int32_t) i;
        }
    }
    int32_t find(const voxel & v) const {
        for (size_t s = slot(v); slots[s] >= 0; s = (s + 1) & (slots.size() - 1)) {
            if (at[slots[s]] == v) { return slots[s]; }
        }
        return -1;
    }
private:
    const std::vector<voxel> & at;
    std::vector<int32_t> slots;
    size_t slot(const voxel & v) const {
        uint64_t h = ((uint64_t) (uint32_t) v[0] << 42) ^ ((uint64_t) (uint32_t) v[1] << 21) ^ (uint32_t) v[2];
        h *= 0x9E3779B97F4A7C15ull;
        return (h ^ h >> 32) & (slots.size() - 1);
    }
};

// f(from, to) for all of n, on some threads
template <typename F> inline void voxel_threads(size_t n, F && f) {
    const size_t n_threads = std::clamp<size_t>(std::min<size_t>(n / 4096, std::thread::hardware_concurrency()), 1, 16);
    std::vector<std::thread> threads;
    for (size_t i = 1; i < n_threads; i++) { threads.emplace_back([&f, n, i, n_threads] { f(n * i / n_threads, n * (i + 1) / n_threads); }); }
    f(size_t(0), n / n_threads);
    for (auto & t : threads) { t.join(); }
}

// for each voxel the rows at the 27 places of a 3 x 3 x 3 kernel around it (x slowest, as its weights lie); the row behind the last one, which holds zeros, where no voxel is
inline std::vector<int32_t> voxel_neighbours(const std::vector<voxel> & at) {
    const voxel_index index(at);
    const size_t n = at.size();
    std::vector<int32_t> res(27 * n);
    voxel_threads(n, [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            for (int k = 0; k < 27; k++) {
                const int32_t j = index.find({ at[i][0] + k / 9 - 1, at[i][1] + k / 3 % 3 - 1, at[i][2] + k % 3 - 1 });
                res[27 * i + k] = j < 0 ? (int32_t) n : j;
            }
        }
    });
    return res;
}

// the voxels cut along their longest side into about n_slices of the same size, the largest first. behind the own rows of a slice stand those that reach voxels around it read
struct voxel_slice {
    std::vector<int32_t> rows;
    size_t n_own = 0;
};
inline std::vector<voxel_slice> voxel_slices(const std::vector<voxel> & at, int n_slices, int reach) {
    voxel lo = at.at(0), hi = lo;
    for (const auto & v : at) {
        for (int c = 0; c < 3; c++) { lo[c] = std::min(lo[c], v[c]); hi[c] = std::max(hi[c], v[c]); }
    }
    int c = 0;
    for (int i = 1; i < 3; i++) { if (hi[i] - lo[i] > hi[c] - lo[c]) { c = i; } }
    std::vector<size_t> planes(hi[c] - lo[c] + 1);
    for (const auto & v : at) { planes[v[c] - lo[c]]++; }
    std::vector<voxel_slice> res;
    size_t n = 0;
    int from = lo[c];
    for (int p = lo[c]; p <= hi[c]; p++) {
        n += planes[p - lo[c]];
        if (p < hi[c] && n * n_slices < at.size() * (res.size() + 1)) { continue; }
        voxel_slice s;
        for (size_t i = 0; i < at.size(); i++) { if (at[i][c] >= from && at[i][c] <= p) { s.rows.push_back((int32_t) i); } }
        s.n_own = s.rows.size();
        for (size_t i = 0; i < at.size(); i++) {
            const int d = at[i][c] < from ? from - at[i][c] : at[i][c] - p;
            if (d > 0 && d <= reach) { s.rows.push_back((int32_t) i); }
        }
        if (s.n_own > 0) { res.push_back(std::move(s)); }
        from = p + 1;
    }
    std::sort(res.begin(), res.end(), [](const auto & a, const auto & b) { return a.rows.size() > b.rows.size(); });
    return res;
}

// each voxel becomes those of its 8 halves whose value is above 0: their places, and for each the part of the row before that it takes (8 parts a row)
struct voxel_split {
    std::vector<voxel>   at;
    std::vector<int32_t> from;
};
inline voxel_split voxel_halves(const std::vector<voxel> & at, const std::vector<float> & flags) {
    voxel_split res;
    for (size_t i = 0; i < at.size(); i++) {
        for (int c = 0; c < 8; c++) {
            if (flags[8 * i + c] > 0.0f) {
                res.at.push_back({ 2 * at[i][0] + (c & 1), 2 * at[i][1] + (c >> 1 & 1), 2 * at[i][2] + (c >> 2) });
                res.from.push_back((int32_t) (8 * i + c));
            }
        }
    }
    return res;
}

// the voxels of a grid with n_to places a side that hold these of a grid with n_from, each once, x slowest
inline std::vector<voxel> voxel_coarse(std::vector<voxel> at, int n_from, int n_to) {
    for (auto & v : at) {
        for (auto & c : v) { c = (int32_t) (((int64_t) 2 * c + 1) * n_to / (2 * n_from)); }
    }
    std::sort(at.begin(), at.end());
    at.erase(std::unique(at.begin(), at.end()), at.end());
    return at;
}

struct voxel_mesh {
    std::vector<std::array<float, 3>>    vertices; // one a voxel
    std::vector<std::array<uint32_t, 3>> faces;
};

// made: 7 values a voxel: where its vertex lies in it, whether the surface crosses its edge along x, y and z, and a weight for the diagonal. The four voxels around such an edge make two triangles
inline voxel_mesh voxel_surface(const std::vector<voxel> & at, const std::vector<float> & made, int n_grid) {
    static constexpr int around[3][4][3] = {
        { { 0, 0, 0 }, { 0, 0, 1 }, { 0, 1, 1 }, { 0, 1, 0 } },
        { { 0, 0, 0 }, { 1, 0, 0 }, { 1, 0, 1 }, { 0, 0, 1 } },
        { { 0, 0, 0 }, { 0, 1, 0 }, { 1, 1, 0 }, { 1, 0, 0 } },
    };
    auto softplus = [](float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); };
    const voxel_index index(at);
    voxel_mesh res;
    res.vertices.resize(at.size());
    for (size_t i = 0; i < at.size(); i++) {
        for (int c = 0; c < 3; c++) { res.vertices[i][c] = (at[i][c] + 2.0f / (1.0f + std::exp(-made[7 * i + c])) - 0.5f) / n_grid - 0.5f; }
        for (int axis = 0; axis < 3; axis++) {
            if (!(made[7 * i + 3 + axis] > 0.0f)) { continue; }
            int32_t q[4];
            for (int j = 0; j < 4; j++) { q[j] = index.find({ at[i][0] + around[axis][j][0], at[i][1] + around[axis][j][1], at[i][2] + around[axis][j][2] }); }
            if (*std::min_element(q, q + 4) < 0) { continue; }
            auto weight = [&](int j) { return softplus(made[7 * (size_t) q[j] + 6]); };
            const uint32_t v[4] = { (uint32_t) q[0], (uint32_t) q[1], (uint32_t) q[2], (uint32_t) q[3] };
            if (weight(0) * weight(2) > weight(1) * weight(3)) {
                res.faces.push_back({ v[0], v[1], v[2] });
                res.faces.push_back({ v[0], v[2], v[3] });
            } else {
                res.faces.push_back({ v[0], v[1], v[3] });
                res.faces.push_back({ v[3], v[1], v[2] });
            }
        }
    }
    return res;
}

// The surface where values on a grid change their sign, one vertex a cell: the middle of where its edges are crossed. cells: of its lowest corner, any order; corners: 8 values each, z changes first.
// The vertices are in steps of the grid. A cell that is not given leaves a hole. Triangles look away from what they enclose
inline voxel_mesh surface_of_values(const std::vector<voxel> & cells, const std::vector<std::array<float, 8>> & corners) {
    static constexpr int around[3][4][3] = {
        { { 0, 0, 0 }, { 0, -1, 0 }, { 0, -1, -1 }, { 0, 0, -1 } },
        { { 0, 0, 0 }, { 0, 0, -1 }, { -1, 0, -1 }, { -1, 0, 0 } },
        { { 0, 0, 0 }, { -1, 0, 0 }, { -1, -1, 0 }, { 0, -1, 0 } },
    };
    const voxel_index index(cells);
    voxel_mesh res;
    res.vertices.resize(cells.size());
    double volume = 0.0;
    for (size_t i = 0; i < cells.size(); i++) {
        const auto & v = corners[i];
        float sum[3] = {};
        int n = 0;
        for (int axis = 0; axis < 3; axis++) {
            const int step = 4 >> axis;
            for (int c = 0; c < 8; c++) {
                if (c & step || (v[c] < 0.0f) == (v[c | step] < 0.0f)) { continue; }
                const float t = v[c] / (v[c] - v[c | step]);
                for (int k = 0; k < 3; k++) { sum[k] += k == axis ? t : (float) (c >> (2 - k) & 1); }
                n++;
            }
        }
        for (int k = 0; k < 3; k++) { res.vertices[i][k] = cells[i][k] + (n ? sum[k] / n : 0.5f); }
    }
    for (size_t i = 0; i < cells.size(); i++) {
        const auto & v = corners[i];
        for (int axis = 0; axis < 3; axis++) {
            if ((v[0] < 0.0f) == (v[4 >> axis] < 0.0f)) { continue; }
            int32_t q[4];
            for (int j = 0; j < 4; j++) { q[j] = index.find({ cells[i][0] + around[axis][j][0], cells[i][1] + around[axis][j][1], cells[i][2] + around[axis][j][2] }); }
            if (*std::min_element(q, q + 4) < 0) { continue; }
            if (v[0] < 0.0f) { std::swap(q[1], q[3]); }
            auto apart = [&](int a, int b) { float d = 0.0f; for (int k = 0; k < 3; k++) { const float x = res.vertices[q[a]][k] - res.vertices[q[b]][k]; d += x * x; } return d; };
            const int from = apart(0, 2) <= apart(1, 3) ? 0 : 1; // the shorter diagonal
            for (int j : { 1, 2 }) {
                res.faces.push_back({ (uint32_t) q[from], (uint32_t) q[(from + j) % 4], (uint32_t) q[(from + j + 1) % 4] });
                const auto & a = res.vertices[res.faces.back()[0]], & b = res.vertices[res.faces.back()[1]], & c = res.vertices[res.faces.back()[2]];
                volume += a[0] * ((double) b[1] * c[2] - (double) b[2] * c[1]) + a[1] * ((double) b[2] * c[0] - (double) b[0] * c[2]) + a[2] * ((double) b[0] * c[1] - (double) b[1] * c[0]);
            }
        }
    }
    if (volume < 0.0) { for (auto & f : res.faces) { std::swap(f[1], f[2]); } }
    return res;
}

// does a triangle touch the box around `at` that reaches `half` to each side? 13 directions in which both could lie apart
inline bool triangle_in_box(const std::array<float, 3> (& corners)[3], const std::array<float, 3> & at, float half) {
    float p[3][3], e[3][3];
    for (int i = 0; i < 3; i++) { for (int c = 0; c < 3; c++) { p[i][c] = corners[i][c] - at[c]; } }
    for (int i = 0; i < 3; i++) { for (int c = 0; c < 3; c++) { e[i][c] = p[(i + 1) % 3][c] - p[i][c]; } }
    auto apart = [&](float x, float y, float z) {
        float least = INFINITY, most = -INFINITY;
        for (const auto & v : p) { const float d = v[0] * x + v[1] * y + v[2] * z; least = std::min(least, d); most = std::max(most, d); }
        const float r = half * (std::fabs(x) + std::fabs(y) + std::fabs(z));
        return least > r || most < -r;
    };
    if (apart(1, 0, 0) || apart(0, 1, 0) || apart(0, 0, 1)) { return false; }
    if (apart(e[0][1] * e[1][2] - e[0][2] * e[1][1], e[0][2] * e[1][0] - e[0][0] * e[1][2], e[0][0] * e[1][1] - e[0][1] * e[1][0])) { return false; }
    for (const auto & v : e) { if (apart(0, -v[2], v[1]) || apart(v[2], 0, -v[0]) || apart(-v[1], v[0], 0)) { return false; } }
    return true;
}

// The blocks of n_block voxels a side that a mesh between -0.5 and 0.5 touches, with one voxel more behind each touched one along each axis. n_grid voxels a side, of 1 / (n_grid - 1). x slowest
inline std::vector<voxel> mesh_blocks(const voxel_mesh & mesh, int n_grid, int n_block) {
    const int n = n_grid / n_block;
    std::vector<uint8_t> all((size_t) n * n * n, 0);
    std::mutex joins;
    voxel_threads(mesh.faces.size(), [&](size_t from, size_t to) {
        std::vector<uint8_t> own(all.size(), 0);
        const float step = 1.0f / (n_grid - 1);
        for (size_t i = from; i < to; i++) {
            const std::array<float, 3> t[3] = { mesh.vertices[mesh.faces[i][0]], mesh.vertices[mesh.faces[i][1]], mesh.vertices[mesh.faces[i][2]] };
            int lo[3], hi[3];
            for (int c = 0; c < 3; c++) {
                lo[c] = std::clamp((int) std::floor((std::min({ t[0][c], t[1][c], t[2][c] }) + 0.5f) / step) - 1, 0, n_grid - 1);
                hi[c] = std::clamp((int) std::floor((std::max({ t[0][c], t[1][c], t[2][c] }) + 0.5f) / step) + 1, 0, n_grid - 1);
            }
            for (int x = lo[0]; x <= hi[0]; x++) { for (int y = lo[1]; y <= hi[1]; y++) { for (int z = lo[2]; z <= hi[2]; z++) {
                const int to_x = std::min(x + 1, n_grid - 1) / n_block, to_y = std::min(y + 1, n_grid - 1) / n_block, to_z = std::min(z + 1, n_grid - 1) / n_block;
                auto slot = [&](int a, int b, int c) -> uint8_t & { return own[((size_t) a * n + b) * n + c]; };
                if (slot(x / n_block, y / n_block, z / n_block) && slot(to_x, to_y, to_z) && x / n_block == to_x && y / n_block == to_y && z / n_block == to_z) { continue; } // nothing new
                if (!triangle_in_box(t, { (x + 0.5f) * step - 0.5f, (y + 0.5f) * step - 0.5f, (z + 0.5f) * step - 0.5f }, 0.5f * step)) { continue; }
                for (int a : { x / n_block, to_x }) { for (int b : { y / n_block, to_y }) { for (int c : { z / n_block, to_z }) { slot(a, b, c) = 1; } } }
            } } }
        }
        const std::lock_guard<std::mutex> lock(joins);
        for (size_t i = 0; i < all.size(); i++) { all[i] |= own[i]; }
    });
    std::vector<voxel> res;
    for (int i = 0; i < n * n * n; i++) { if (all[i]) { res.push_back({ i / (n * n), i / n % n, i % n }); } }
    return res;
}

// the surface in blocks of n_block^3 values each, x slowest. Values lie on n_grid points a side, the last one of each axis does not count. Between -0.5 and 0.5
inline voxel_mesh surface_of_blocks(const std::vector<voxel> & blocks, const std::vector<float> & values, int n_grid, int n_block, float level) {
    const voxel_index index(blocks);
    const size_t n_each = (size_t) n_block * n_block * n_block;
    std::vector<voxel> cells;
    std::vector<std::array<float, 8>> corners;
    std::mutex joins;
    std::vector<std::pair<size_t, std::pair<std::vector<voxel>, std::vector<std::array<float, 8>>>>> parts;
    voxel_threads(blocks.size(), [&](size_t from, size_t to) {
        std::pair<std::vector<voxel>, std::vector<std::array<float, 8>>> own;
        for (size_t i = from; i < to; i++) {
            int32_t close[8];
            for (int c = 0; c < 8; c++) { close[c] = index.find({ blocks[i][0] + (c >> 2), blocks[i][1] + (c >> 1 & 1), blocks[i][2] + (c & 1) }); }
            for (int x = 0; x < n_block; x++) { for (int y = 0; y < n_block; y++) { for (int z = 0; z < n_block; z++) {
                const voxel at = { blocks[i][0] * n_block + x, blocks[i][1] * n_block + y, blocks[i][2] * n_block + z };
                if (std::max({ at[0], at[1], at[2] }) + 1 >= n_grid - 1) { continue; }
                std::array<float, 8> v;
                bool there = true, below = false, above = false;
                for (int c = 0; c < 8 && there; c++) {
                    const int a = x + (c >> 2), b = y + (c >> 1 & 1), d = z + (c & 1);
                    const int32_t row = close[(a / n_block) << 2 | (b / n_block) << 1 | d / n_block];
                    there = row >= 0;
                    if (!there) { break; }
                    v[c] = values[row * n_each + ((size_t) (a % n_block) * n_block + b % n_block) * n_block + d % n_block] - level;
                    (v[c] < 0.0f ? below : above) = true;
                }
                if (there && below && above) { own.first.push_back(at); own.second.push_back(v); }
            } } }
        }
        const std::lock_guard<std::mutex> lock(joins);
        parts.push_back({ from, std::move(own) });
    });
    std::sort(parts.begin(), parts.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    for (auto & p : parts) {
        cells.insert(cells.end(), p.second.first.begin(), p.second.first.end());
        corners.insert(corners.end(), p.second.second.begin(), p.second.second.end());
    }
    auto res = surface_of_values(cells, corners);
    for (auto & v : res.vertices) { for (float & x : v) { x = x / (n_grid - 1) - 0.5f; } }
    return res;
}

// The surface where a field changes its sign, in the cube from -reach to reach. ask: the values, -1 to 1, of points. It is asked on a grid of n_first points a side,
// then n_times on one twice as fine, there only beside a change of the sign and where values are below `band`
inline bool surface_of_field(const std::function<bool(const std::vector<std::array<float, 3>> & points, std::vector<float> & values)> & ask, int n_first, int n_times, float reach, float band, voxel_mesh & mesh) {
    std::vector<float> grid;
    int n = n_first;
    auto place = [&](size_t i) {
        const float step = 2.0f * reach / (n - 1);
        return std::array<float, 3>{ i / ((size_t) n * n) * step - reach, i / n % n * step - reach, i % n * step - reach };
    };
    for (int time = 0; time <= n_times; time++) {
        std::vector<uint8_t> asked;
        if (time > 0) {
            const int m = n, r = time == n_times ? 2 : 3; // points around a marked one of the coarse grid
            n = 2 * m - 1;
            asked.assign((size_t) n * n * n, 0);
            std::vector<uint8_t> marked(grid.size(), 0);
            const int steps[3] = { m * m, m, 1 };
            voxel_threads(grid.size(), [&](size_t from, size_t to) {
                for (size_t i = from; i < to; i++) {
                    bool close = std::fabs(grid[i]) < band;
                    for (int axis = 0; axis < 3 && !close; axis++) {
                        const int at = (int) (i / steps[axis] % m);
                        close = (at > 0 && (grid[i - steps[axis]] < 0.0f) != (grid[i] < 0.0f)) || (at + 1 < m && (grid[i + steps[axis]] < 0.0f) != (grid[i] < 0.0f));
                    }
                    marked[i] = close;
                }
            });
            std::vector<float> fine((size_t) n * n * n);
            voxel_threads(n, [&](size_t from, size_t to) {
                for (int x = (int) from; x < (int) to; x++) {
                    for (int y = 0; y < n; y++) { for (int z = 0; z < n; z++) { fine[((size_t) x * n + y) * n + z] = grid[((size_t) (x / 2) * m + y / 2) * m + z / 2]; } }
                    for (int cx = std::max(0, (x - r + 1) / 2); cx < m && 2 * cx <= x + r; cx++) {
                        for (int cy = 0; cy < m; cy++) { for (int cz = 0; cz < m; cz++) {
                            if (!marked[((size_t) cx * m + cy) * m + cz]) { continue; }
                            const int z0 = std::max(0, 2 * cz - r), z1 = std::min(n - 1, 2 * cz + r);
                            for (int y = std::max(0, 2 * cy - r); y <= std::min(n - 1, 2 * cy + r); y++) { std::fill_n(&asked[((size_t) x * n + y) * n + z0], z1 - z0 + 1, uint8_t(1)); }
                        } }
                    }
                }
            });
            grid = std::move(fine);
        } else {
            grid.assign((size_t) n * n * n, 0.0f);
            asked.assign(grid.size(), 1);
        }
        std::vector<size_t> rows;
        for (size_t i = 0; i < asked.size(); i++) { if (asked[i]) { rows.push_back(i); } }
        std::vector<std::array<float, 3>> points(rows.size());
        for (size_t i = 0; i < rows.size(); i++) { points[i] = place(rows[i]); }
        std::vector<float> values;
        if (!rows.empty() && (!ask(points, values) || values.size() != rows.size())) { return false; }
        for (size_t i = 0; i < rows.size(); i++) { grid[rows[i]] = values[i]; }
    }
    std::vector<voxel> cells;
    std::vector<std::array<float, 8>> corners;
    for (int x = 0; x + 1 < n; x++) { for (int y = 0; y + 1 < n; y++) { for (int z = 0; z + 1 < n; z++) {
        std::array<float, 8> v;
        int below = 0;
        for (int c = 0; c < 8; c++) { v[c] = grid[((size_t) (x + (c >> 2)) * n + y + (c >> 1 & 1)) * n + z + (c & 1)]; below += v[c] < 0.0f; }
        if (below > 0 && below < 8) { cells.push_back({ x, y, z }); corners.push_back(v); }
    } } }
    mesh = surface_of_values(cells, corners);
    for (auto & v : mesh.vertices) { for (float & p : v) { p = p * 2.0f * reach / (n - 1) - reach; } }
    return true;
}

// the voxels that a mesh between 0 and 1 touches, n_grid of them a side, sorted, x slowest
inline std::vector<voxel> mesh_voxels(const voxel_mesh & mesh, int n_grid) {
    std::vector<voxel> res;
    std::mutex joins;
    voxel_threads(mesh.faces.size(), [&](size_t from, size_t to) {
        std::vector<voxel> own;
        for (size_t i = from; i < to; i++) {
            const std::array<float, 3> t[3] = { mesh.vertices[mesh.faces[i][0]], mesh.vertices[mesh.faces[i][1]], mesh.vertices[mesh.faces[i][2]] };
            int lo[3], hi[3];
            for (int c = 0; c < 3; c++) {
                lo[c] = std::clamp((int) std::floor(std::min({ t[0][c], t[1][c], t[2][c] }) * n_grid), 0, n_grid - 1);
                hi[c] = std::clamp((int) std::floor(std::max({ t[0][c], t[1][c], t[2][c] }) * n_grid), 0, n_grid - 1);
            }
            for (int x = lo[0]; x <= hi[0]; x++) { for (int y = lo[1]; y <= hi[1]; y++) { for (int z = lo[2]; z <= hi[2]; z++) {
                if (triangle_in_box(t, { (x + 0.5f) / n_grid, (y + 0.5f) / n_grid, (z + 0.5f) / n_grid }, 0.5f / n_grid)) { own.push_back({ x, y, z }); }
            } } }
        }
        std::sort(own.begin(), own.end());
        own.erase(std::unique(own.begin(), own.end()), own.end());
        const std::lock_guard<std::mutex> lock(joins);
        res.insert(res.end(), own.begin(), own.end());
    });
    std::sort(res.begin(), res.end());
    res.erase(std::unique(res.begin(), res.end()), res.end());
    return res;
}

// what lies at a point of space (in voxels), from the values of the voxels around it: `values` has n of each voxel in `index`. The nearest ones where none of the 8 around it is there
inline void voxel_look(const voxel_index & index, const std::vector<float> & values, int n, const std::array<float, 3> & at, float * out) {
    std::fill_n(out, n, 0.0f);
    const int base[3] = { (int) std::floor(at[0] - 0.5f), (int) std::floor(at[1] - 0.5f), (int) std::floor(at[2] - 0.5f) };
    float sum = 0.0f;
    for (int reach = 0; reach <= 3 && sum <= 1e-6f; reach++) {
        for (int x = base[0] - reach; x <= base[0] + 1 + reach; x++) { for (int y = base[1] - reach; y <= base[1] + 1 + reach; y++) { for (int z = base[2] - reach; z <= base[2] + 1 + reach; z++) {
            const int32_t i = index.find({ x, y, z });
            if (i < 0) { continue; }
            const float d[3] = { std::fabs(x + 0.5f - at[0]), std::fabs(y + 0.5f - at[1]), std::fabs(z + 0.5f - at[2]) };
            const float w = reach == 0 ? (1.0f - d[0]) * (1.0f - d[1]) * (1.0f - d[2]) : 1.0f / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            sum += w;
            for (int c = 0; c < n; c++) { out[c] += w * values[(size_t) i * n + c]; }
        } } }
    }
    if (sum > 0.0f) { for (int c = 0; c < n; c++) { out[c] /= sum; } }
}

// puts the middle of a mesh to 0 and its longest side to `size`
inline void mesh_fit(voxel_mesh & mesh, float size) {
    float least[3] = { INFINITY, INFINITY, INFINITY }, most[3] = { -INFINITY, -INFINITY, -INFINITY }, longest = 0.0f;
    for (const auto & v : mesh.vertices) { for (int c = 0; c < 3; c++) { least[c] = std::min(least[c], v[c]); most[c] = std::max(most[c], v[c]); } }
    for (int c = 0; c < 3; c++) { longest = std::max(longest, most[c] - least[c]); }
    if (!(longest > 0.0f)) { return; }
    for (auto & v : mesh.vertices) { for (int c = 0; c < 3; c++) { v[c] = (v[c] - 0.5f * (least[c] + most[c])) * size / longest; } }
}

// of each vertex, not of length 1 where its triangles look apart
inline std::vector<std::array<float, 3>> mesh_normals(const voxel_mesh & mesh) {
    std::vector<std::array<float, 3>> res(mesh.vertices.size(), { 0.0f, 0.0f, 0.0f });
    for (const auto & f : mesh.faces) {
        float a[3], b[3];
        for (int c = 0; c < 3; c++) { a[c] = mesh.vertices[f[1]][c] - mesh.vertices[f[0]][c]; b[c] = mesh.vertices[f[2]][c] - mesh.vertices[f[0]][c]; }
        const float n[3] = { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
        const float length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (int i = 0; length > 0.0f && i < 3; i++) { for (int c = 0; c < 3; c++) { res[f[i]][c] += n[c] / length / 6.0f; } }
    }
    return res;
}

// closes holes: a line of a triangle that no other triangle has borders one, and where such lines make a ring no longer than `most` a new corner in its middle joins all of it. How many
// looks: 6 values a corner, or none
inline size_t mesh_mend(voxel_mesh & mesh, std::vector<float> & looks, float most) {
    struct line { uint64_t key; uint32_t a, b; }; // a to b as its triangle goes
    std::vector<line> lines;
    lines.reserve(mesh.faces.size() * 3);
    for (const auto & f : mesh.faces) {
        for (int k = 0; k < 3; k++) {
            const uint32_t a = f[k], b = f[(k + 1) % 3];
            lines.push_back({ (uint64_t) std::min(a, b) << 32 | std::max(a, b), a, b });
        }
    }
    std::sort(lines.begin(), lines.end(), [](const line & x, const line & y) { return x.key < y.key; });
    std::map<uint32_t, std::vector<size_t>> at; // the open lines of a corner
    std::vector<line> open;
    for (size_t i = 0, n; i < lines.size(); i += n) {
        for (n = 1; i + n < lines.size() && lines[i + n].key == lines[i].key; n++) {}
        if (n == 1) { at[lines[i].a].push_back(open.size()); at[lines[i].b].push_back(open.size()); open.push_back(lines[i]); }
    }
    std::vector<bool> used(open.size());
    const bool looked = looks.size() == mesh.vertices.size() * 6;
    size_t n_closed = 0;
    for (size_t first = 0; first < open.size(); first++) {
        std::vector<uint32_t> ring = { open[first].a };
        double length = 0.0;
        // a corner where two holes meet has more than two open lines: which of them go together is not known, so the way ends there
        for (size_t i = first; !used[i]; ) {
            used[i] = true;
            const uint32_t from = ring.back(), to = open[i].a == from ? open[i].b : open[i].a;
            const auto & p = mesh.vertices[from], & q = mesh.vertices[to];
            length += std::sqrt((double) (p[0] - q[0]) * (p[0] - q[0]) + (double) (p[1] - q[1]) * (p[1] - q[1]) + (double) (p[2] - q[2]) * (p[2] - q[2]));
            const auto & next = at[to];
            if (next.size() != 2) { ring.clear(); break; }
            if (to == ring[0]) { break; }
            ring.push_back(to);
            i = next[0] == i ? next[1] : next[0];
        }
        if (ring.size() < 3 || length > most) { continue; }
        const uint32_t middle = (uint32_t) mesh.vertices.size();
        std::array<float, 3> sum = {};
        std::array<float, 6> look = {};
        for (uint32_t v : ring) {
            for (int c = 0; c < 3; c++) { sum[c] += mesh.vertices[v][c] / ring.size(); }
            for (int c = 0; c < 6 && looked; c++) { look[c] += looks[(size_t) v * 6 + c] / ring.size(); }
        }
        mesh.vertices.push_back(sum);
        if (looked) { looks.insert(looks.end(), look.begin(), look.end()); }
        for (size_t k = 0; k < ring.size(); k++) { mesh.faces.push_back({ ring[(k + 1) % ring.size()], ring[k], middle }); } // against the triangle beside the first line
        n_closed++;
    }
    return n_closed;
}

// The same surface with about n_faces triangles: all vertices in a cell of a coarser grid become one. It lies where the planes of the triangles around it meet, so edges and corners stay.
// shortcut: cells of one size everywhere; joining edge by edge spends fewer triangles on flat parts, do it when an object of a few thousand is asked for
inline void mesh_fewer(voxel_mesh & mesh, std::vector<float> & looks, size_t n_faces) {
    if (mesh.faces.size() <= n_faces) { return; }
    float least[3], size = 0.0f;
    for (int c = 0; c < 3; c++) {
        float most = -std::numeric_limits<float>::max();
        least[c] = std::numeric_limits<float>::max();
        for (const auto & v : mesh.vertices) { least[c] = std::min(least[c], v[c]); most = std::max(most, v[c]); }
        size = std::max(size, most - least[c]);
    }
    double area = 0.0;
    struct plane { float n[3], d; }; // n is as long as twice the area
    std::vector<plane> planes(mesh.faces.size());
    for (size_t i = 0; i < planes.size(); i++) {
        const auto & f = mesh.faces[i];
        const float * a = mesh.vertices[f[0]].data(), * b = mesh.vertices[f[1]].data(), * c = mesh.vertices[f[2]].data();
        const float u[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] }, v[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
        plane & p = planes[i];
        for (int k = 0; k < 3; k++) { p.n[k] = u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3]; }
        p.d = p.n[0] * a[0] + p.n[1] * a[1] + p.n[2] * a[2];
        area += 0.5 * std::sqrt(p.n[0] * p.n[0] + p.n[1] * p.n[1] + p.n[2] * p.n[2]);
    }
    float cell = (float) std::sqrt(3.0 * area / n_faces); // a surface at any angle passes 1.5 cells for each square of the cell's side, with two triangles each
    std::vector<uint32_t> of(mesh.vertices.size());
    std::vector<std::array<uint32_t, 3>> faces;
    size_t n_cells = 0;
    for (int again = 0; again < 5; again++) {
        std::vector<std::pair<uint64_t, uint32_t>> cells(of.size());
        for (size_t i = 0; i < of.size(); i++) {
            uint64_t key = 0;
            for (int c = 0; c < 3; c++) { key = key << 21 | (uint64_t) std::min(2097151.0f, (mesh.vertices[i][c] - least[c]) / cell); }
            cells[i] = { key, (uint32_t) i };
        }
        std::sort(cells.begin(), cells.end());
        n_cells = 0;
        for (size_t i = 0; i < cells.size(); i++) {
            n_cells += i > 0 && cells[i].first != cells[i - 1].first;
            of[cells[i].second] = (uint32_t) n_cells;
        }
        n_cells++;
        std::vector<std::pair<std::array<uint32_t, 3>, std::array<uint32_t, 3>>> left; // sorted to find doubles, and as it turns
        for (const auto & f : mesh.faces) {
            const std::array<uint32_t, 3> t = { of[f[0]], of[f[1]], of[f[2]] };
            if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) { continue; }
            auto key = t;
            std::sort(key.begin(), key.end());
            left.push_back({ key, t });
        }
        std::sort(left.begin(), left.end());
        faces.clear();
        for (size_t i = 0; i < left.size(); i++) {
            if (i == 0 || left[i].first != left[i - 1].first) { faces.push_back(left[i].second); }
        }
        if (faces.size() <= n_faces + n_faces / 10 && faces.size() + n_faces / 5 >= n_faces) { break; }
        if (again == 4) { break; } // the cell of the last try is that of the vertices
        cell *= (float) std::sqrt((double) faces.size() / n_faces);
    }
    struct sums { double a[6] = {}, b[3] = {}, at[3] = {}; float looks[6] = {}; uint32_t n = 0; };
    std::vector<sums> all(n_cells);
    for (size_t i = 0; i < of.size(); i++) {
        sums & s = all[of[i]];
        s.n++;
        for (int c = 0; c < 3; c++) { s.at[c] += mesh.vertices[i][c]; }
        for (int c = 0; c < 6; c++) { s.looks[c] += looks[6 * i + c]; }
    }
    for (size_t i = 0; i < planes.size(); i++) {
        const plane & p = planes[i];
        const double length = std::sqrt((double) p.n[0] * p.n[0] + (double) p.n[1] * p.n[1] + (double) p.n[2] * p.n[2]);
        if (length <= 0.0) { continue; }
        for (uint32_t v : mesh.faces[i]) {
            sums & s = all[of[v]];
            const double w = 1.0 / length; // n n^T / length: a plane counts by its area
            for (int k = 0, r = 0; r < 3; r++) { for (int c = r; c < 3; c++) { s.a[k++] += w * p.n[r] * p.n[c]; } }
            for (int c = 0; c < 3; c++) { s.b[c] += w * p.n[c] * p.d; }
        }
    }
    voxel_mesh res;
    res.faces = std::move(faces);
    res.vertices.resize(n_cells);
    looks.assign(6 * n_cells, 0.0f);
    for (size_t i = 0; i < n_cells; i++) {
        const sums & s = all[i];
        double m[3];
        for (int c = 0; c < 3; c++) { m[c] = s.at[c] / s.n; }
        const double pull = 0.02 * (s.a[0] + s.a[3] + s.a[5]) + 1e-30; // suspect: how much the middle of the old vertices counts, where the planes leave the place open
        const double A[3][3] = { { s.a[0] + pull, s.a[1], s.a[2] }, { s.a[1], s.a[3] + pull, s.a[4] }, { s.a[2], s.a[4], s.a[5] + pull } };
        const double b[3] = { s.b[0] + pull * m[0], s.b[1] + pull * m[1], s.b[2] + pull * m[2] };
        auto det = [](const double (&x)[3][3]) { return x[0][0] * (x[1][1] * x[2][2] - x[1][2] * x[2][1]) - x[0][1] * (x[1][0] * x[2][2] - x[1][2] * x[2][0]) + x[0][2] * (x[1][0] * x[2][1] - x[1][1] * x[2][0]); };
        const double d = det(A);
        for (int c = 0; c < 3; c++) {
            double x[3][3];
            for (int r = 0; r < 3; r++) { for (int k = 0; k < 3; k++) { x[r][k] = k == c ? b[r] : A[r][k]; } }
            const double at = d != 0.0 ? det(x) / d : m[c];
            res.vertices[i][c] = (float) std::clamp(at, m[c] - cell, m[c] + cell);
        }
        for (int c = 0; c < 6; c++) { looks[6 * i + c] = s.looks[c] / s.n; }
    }
    mesh = std::move(res);
}

// A GLB file. looks: 6 values from 0 to 1 a vertex: red, green, blue as on a screen, metal, rough, alpha.
// shortcut: a colour a vertex and one metal and roughness for all; a texture needs the surface laid out flat, do it when smaller files are asked for
inline bool write_glb(const std::string & path, const voxel_mesh & mesh, const std::vector<float> & looks) {
    const size_t n = mesh.vertices.size();
    if (n == 0 || mesh.faces.empty() || looks.size() != 6 * n) { return false; }
    std::vector<uint32_t> row(n, UINT32_MAX); // vertices that no triangle uses stay out
    std::vector<uint32_t> used;
    for (const auto & f : mesh.faces) {
        for (uint32_t v : f) {
            if (row[v] == UINT32_MAX) { row[v] = (uint32_t) used.size(); used.push_back(v); }
        }
    }
    std::string bin;
    bin.reserve(used.size() * 20 + mesh.faces.size() * 12);
    auto put = [&](const void * p, size_t size) { bin.append((const char *) p, size); };
    float least[3], most[3];
    std::fill(least, least + 3, std::numeric_limits<float>::max());
    std::fill(most, most + 3, -std::numeric_limits<float>::max());
    double metal = 0.0, rough = 0.0;
    for (uint32_t v : used) {
        const float p[3] = { mesh.vertices[v][0], mesh.vertices[v][2], -mesh.vertices[v][1] }; // up is y in such a file
        for (int c = 0; c < 3; c++) { least[c] = std::min(least[c], p[c]); most[c] = std::max(most[c], p[c]); }
        put(p, sizeof(p));
        metal += std::clamp(looks[6 * (size_t) v + 3], 0.0f, 1.0f);
        rough += std::clamp(looks[6 * (size_t) v + 4], 0.0f, 1.0f);
    }
    for (uint32_t v : used) {
        uint16_t c[4] = { 0, 0, 0, 65535 };
        for (int i = 0; i < 3; i++) {
            const float s = std::clamp(looks[6 * (size_t) v + i], 0.0f, 1.0f);
            c[i] = (uint16_t) std::lround(65535.0f * (s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f))); // colours of vertices are linear in light
        }
        put(c, sizeof(c));
    }
    for (const auto & f : mesh.faces) {
        const uint32_t t[3] = { row[f[0]], row[f[1]], row[f[2]] };
        put(t, sizeof(t));
    }
    char text[2048];
    const size_t m = used.size(), n_index = 3 * mesh.faces.size();
    std::snprintf(text, sizeof(text), "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"COLOR_0\":1},\"indices\":2,\"material\":0}]}],"
        "\"materials\":[{\"doubleSided\":true,\"pbrMetallicRoughness\":{\"metallicFactor\":%.4f,\"roughnessFactor\":%.4f}}],"
        "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\",\"min\":[%.7g,%.7g,%.7g],\"max\":[%.7g,%.7g,%.7g]},"
        "{\"bufferView\":1,\"componentType\":5123,\"normalized\":true,\"count\":%zu,\"type\":\"VEC4\"},{\"bufferView\":2,\"componentType\":5125,\"count\":%zu,\"type\":\"SCALAR\"}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%zu,\"target\":34962},{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34963}],\"buffers\":[{\"byteLength\":%zu}]}",
        metal / m, rough / m, m, least[0], least[1], least[2], most[0], most[1], most[2], m, n_index, 12 * m, 12 * m, 8 * m, 20 * m, 4 * n_index, bin.size());
    std::string json = text;
    json.resize((json.size() + 3) / 4 * 4, ' ');
    if (bin.size() + json.size() + 28 > UINT32_MAX) { return false; }
    const uint32_t head[5] = { 0x46546C67u, 2, (uint32_t) (28 + json.size() + bin.size()), (uint32_t) json.size(), 0x4E4F534Au }, second[2] = { (uint32_t) bin.size(), 0x004E4942u };
    std::ofstream f(std::filesystem::u8path(path), std::ios::binary);
    f.write((const char *) head, sizeof(head));
    f.write(json.data(), (std::streamsize) json.size());
    f.write((const char *) second, sizeof(second));
    f.write(bin.data(), (std::streamsize) bin.size());
    f.close();
    return f.good();
}
