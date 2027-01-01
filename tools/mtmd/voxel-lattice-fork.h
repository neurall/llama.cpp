#pragma once

#include "voxel-mesh-fork.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

// What a network needs that works on the voxels of a surface: their order along a curve, the voxels beside them, some of them far apart, and those that a corner reads.

// how far along Hilbert's curve through a cube of 2^16 places a side a place lies
inline uint64_t hilbert_place(uint32_t x, uint32_t y, uint32_t z) {
    for (int i = 15; i > 0; i--) {
        const uint32_t q = 1u << i, p = q - 1;
        if (x & q) { x ^= p; }
        for (uint32_t * o : { &y, &z }) {
            if (*o & q) { x ^= p; } else { const uint32_t t = (x ^ *o) & p; x ^= t; *o ^= t; }
        }
    }
    y ^= x;
    z ^= y;
    uint32_t t = 0;
    for (int i = 15; i > 0; i--) { if (z & (1u << i)) { t ^= (1u << i) - 1; } }
    x ^= t; y ^= t; z ^= t;
    uint64_t res = 0;
    for (int i = 0; i < 16; i++) { res |= (uint64_t) (x >> i & 1) << (3 * i + 2) | (uint64_t) (y >> i & 1) << (3 * i + 1) | (uint64_t) (z >> i & 1) << (3 * i); }
    return res;
}

// the rows of the voxels along the curve. swapped: x and y change places, moved: added to all three
inline std::vector<int32_t> hilbert_order(const std::vector<voxel> & at, bool swapped, int moved) {
    std::vector<uint64_t> place(at.size());
    voxel_threads(at.size(), [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) { const auto & v = at[i]; place[i] = hilbert_place(v[swapped] + moved, v[!swapped] + moved, v[2] + moved); }
    });
    std::vector<int32_t> res(at.size());
    std::iota(res.begin(), res.end(), 0);
    std::sort(res.begin(), res.end(), [&](int32_t a, int32_t b) { return place[a] < place[b]; });
    return res;
}

// all places up to `below` before and `above` behind the given ones along each axis, inside of a grid with n places a side, sorted, x slowest. below, above: 0 or 1
inline std::vector<voxel> voxels_grown(const std::vector<voxel> & at, int n, int below, int above) {
    const size_t n_words = (n + 63) / 64, plane = n * n_words;
    std::vector<uint64_t> bits(n * plane, 0), next(bits.size());
    for (const auto & v : at) { bits[v[0] * plane + v[1] * n_words + v[2] / 64] |= uint64_t(1) << (v[2] % 64); }
    voxel_threads(n, [&](size_t from, size_t to) { // along z and y, inside of a plane
        std::vector<uint64_t> wide(plane);
        for (size_t x = from; x < to; x++) {
            const uint64_t * in = &bits[x * plane];
            for (size_t i = 0; i < plane; i++) {
                const size_t w = i % n_words;
                uint64_t o = in[i];
                if (above) { o |= in[i] << 1 | (w > 0 ? in[i - 1] >> 63 : 0); }
                if (below) { o |= in[i] >> 1 | (w + 1 < n_words ? in[i + 1] << 63 : 0); }
                wide[i] = o;
            }
            for (size_t i = 0; i < plane; i++) {
                next[x * plane + i] = wide[i] | (above && i >= n_words ? wide[i - n_words] : 0) | (below && i + n_words < plane ? wide[i + n_words] : 0);
            }
        }
    });
    std::vector<std::vector<voxel>> planes(n);
    voxel_threads(n, [&](size_t from, size_t to) {
        for (size_t x = from; x < to; x++) {
            for (size_t i = 0; i < plane; i++) {
                uint64_t o = next[x * plane + i] | (above && x > 0 ? next[(x - 1) * plane + i] : 0) | (below && x + 1 < (size_t) n ? next[(x + 1) * plane + i] : 0);
                for (int b = 0; o != 0; b++, o >>= 1) {
                    const int z = (int) (i % n_words) * 64 + b;
                    if ((o & 1) && z < n) { planes[x].push_back({ (int32_t) x, (int32_t) (i / n_words), z }); }
                }
            }
        }
    });
    std::vector<voxel> res;
    for (const auto & p : planes) { res.insert(res.end(), p.begin(), p.end()); }
    return res;
}

// exactly n of the voxels, sorted: those that lie far from each other where there are more, new ones beside them where there are fewer. draw: a random number
inline std::vector<voxel> voxels_apart(std::vector<voxel> at, size_t n, int n_grid, const std::function<uint64_t()> & draw) {
    while (!at.empty() && at.size() < n) {
        const auto wide = voxels_grown(at, n_grid, 1, 1);
        const voxel_index index(at);
        std::vector<voxel> more;
        for (const auto & v : wide) { if (index.find(v) < 0) { more.push_back(v); } }
        if (more.empty()) { return {}; } // the grid is full
        const size_t n_more = std::min(more.size(), n - at.size());
        for (size_t i = 0; i < n_more && n_more < more.size(); i++) { std::swap(more[i], more[i + draw() % (more.size() - i)]); }
        auto all = at;
        all.insert(all.end(), more.begin(), more.begin() + n_more);
        std::sort(all.begin(), all.end());
        at = std::move(all);
    }
    if (at.size() <= n) { return at; }
    const size_t m = at.size();
    std::vector<int32_t> x(m), y(m), z(m), far_off(m, std::numeric_limits<int32_t>::max());
    for (size_t i = 0; i < m; i++) { x[i] = at[i][0]; y[i] = at[i][1]; z[i] = at[i][2]; }
    std::vector<voxel> res;
    for (size_t now = 0; res.size() < n; ) {
        res.push_back(at[now]);
        const int32_t a = x[now], b = y[now], c = z[now];
        int32_t most = 0;
        for (size_t i = 0; i < m; i++) {
            const int32_t d = (x[i] - a) * (x[i] - a) + (y[i] - b) * (y[i] - b) + (z[i] - c) * (z[i] - c);
            far_off[i] = std::min(far_off[i], d);
            most = std::max(most, far_off[i]);
        }
        now = std::find(far_off.begin(), far_off.end(), most) - far_off.begin();
    }
    std::sort(res.begin(), res.end());
    return res;
}

// The voxels that a corner of the grid can read, the nearest first: from the corner to their middles, in halves of a voxel. All that lie nearer than 3 times half the diagonal of a voxel
inline const std::vector<std::array<int, 3>> & corner_reach() {
    static const std::vector<std::array<int, 3>> res = []() {
        std::vector<std::array<int, 3>> all;
        for (int x = -5; x <= 5; x += 2) { for (int y = -5; y <= 5; y += 2) { for (int z = -5; z <= 5; z += 2) { if (x * x + y * y + z * z < 27) { all.push_back({ x, y, z }); } } } }
        std::stable_sort(all.begin(), all.end(), [](const auto & a, const auto & b) { return a[0] * a[0] + a[1] * a[1] + a[2] * a[2] < b[0] * b[0] + b[1] * b[1] + b[2] * b[2]; });
        return all;
    }();
    return res;
}

// for each corner the rows of its n_near nearest voxels and which of corner_reach() each one is. -1: there are no more
inline void corner_voxels(const voxel_index & index, const std::vector<voxel> & corners, int n_near, std::vector<int32_t> & rows, std::vector<int8_t> & which) {
    const auto & reach = corner_reach();
    rows.assign(corners.size() * n_near, -1);
    which.assign(rows.size(), -1);
    voxel_threads(corners.size(), [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            int n = 0;
            for (size_t k = 0; k < reach.size() && n < n_near; k++) {
                const int32_t row = index.find({ corners[i][0] + (reach[k][0] - 1) / 2, corners[i][1] + (reach[k][1] - 1) / 2, corners[i][2] + (reach[k][2] - 1) / 2 });
                if (row < 0) { continue; }
                rows[i * n_near + n]  = row;
                which[i * n_near + n] = (int8_t) k;
                n++;
            }
        }
    });
}
