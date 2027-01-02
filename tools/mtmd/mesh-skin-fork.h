#pragma once

#include "mesh-bones-fork.h"

#include <atomic>
#include <queue>
#include <unordered_map>

// How much each bone moves each corner of a mesh, as UniRig (github.com/VAST-AI-Research/UniRig) goes about it: a first guess by the way through the body from a bone to a corner, which its
// network reads beside the points of the mesh, and the way from those points back to all corners. What needs no network stands here. The mesh lies from -1 to 1

namespace mesh_skin {

using place = std::array<float, 3>;

inline float apart(const place & a, const place & b) { return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])); }

// points that know where on the mesh they lie: a part of each of three corners
struct points : mesh_points {
    std::vector<std::array<uint32_t, 3>> corners;
    std::vector<place>                   parts;
};

// n points, up to n_corners of them corners of the mesh, the others anywhere on its triangles, the large ones more often than by their size: its networks learned it like that
inline points points_of(const voxel_mesh & mesh, size_t n, size_t n_corners, uint64_t seed) {
    points res;
    std::mt19937_64 draw(seed);
    std::uniform_real_distribution<double> any(0.0, 1.0);
    auto normals = mesh_normals(mesh);
    for (auto & x : normals) { const float l = apart(x, { 0, 0, 0 }); for (float & y : x) { y /= std::max(l, 1e-30f); } }
    std::vector<uint32_t> of(mesh.vertices.size());
    for (size_t i = 0; i < of.size(); i++) { of[i] = (uint32_t) i; }
    const size_t m = std::min({ n, n_corners, of.size() });
    for (size_t i = 0; i < m; i++) {
        std::swap(of[i], of[i + draw() % (of.size() - i)]);
        res.at.push_back(mesh.vertices[of[i]]);
        res.normals.push_back(normals[of[i]]);
        res.corners.push_back({ of[i], of[i], of[i] });
        res.parts.push_back({ 1.0f, 0.0f, 0.0f });
    }
    std::vector<double> until;
    std::vector<place>  flat;
    double sum = 0.0;
    for (const auto & f : mesh.faces) {
        const auto & a = mesh.vertices[f[0]], & b = mesh.vertices[f[1]], & c = mesh.vertices[f[2]];
        const double u[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] }, v[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
        const double x[3] = { u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0] }, l = x[0] * x[0] + x[1] * x[1] + x[2] * x[2], r = std::max(std::sqrt(l), 1e-30);
        flat.push_back({ (float) (x[0] / r), (float) (x[1] / r), (float) (x[2] / r) });
        until.push_back(sum += l);
    }
    if (!(sum > 0.0)) { return {}; }
    while (res.at.size() < n) {
        const size_t j = std::min<size_t>(std::upper_bound(until.begin(), until.end(), any(draw) * sum) - until.begin(), until.size() - 1);
        float s = (float) any(draw), t = (float) any(draw);
        if (s + t > 1.0f) { s = 1.0f - s; t = 1.0f - t; }
        const auto & f = mesh.faces[j];
        const place part = { 1.0f - s - t, s, t };
        place p = { 0, 0, 0 };
        for (int k = 0; k < 3; k++) { for (int c = 0; c < 3; c++) { p[c] += part[k] * mesh.vertices[f[k]][c]; } }
        res.at.push_back(p);
        res.normals.push_back(flat[j]);
        res.corners.push_back({ (uint32_t) f[0], (uint32_t) f[1], (uint32_t) f[2] });
        res.parts.push_back(part);
    }
    return res;
}

// the small cubes of a grid that points lie in, from the lowest one on
inline std::vector<voxel> cubes_of(const std::vector<place> & at, float size) {
    place least = at.at(0);
    for (const auto & p : at) { for (int c = 0; c < 3; c++) { least[c] = std::min(least[c], p[c]); } }
    std::vector<voxel> res;
    for (const auto & p : at) { res.push_back({ (int32_t) ((p[0] - least[0]) / size), (int32_t) ((p[1] - least[1]) / size), (int32_t) ((p[2] - least[2]) / size) }); }
    return res;
}

// of each point its number along a curve through space: 0 Morton, 1 the same with the first two axes changed over, 2 Hilbert (Skilling 2004), 3 the same changed over
inline std::vector<uint64_t> along(const std::vector<voxel> & at, int curve) {
    int32_t most = 0;
    for (const auto & v : at) { for (int32_t x : v) { most = std::max(most, x); } }
    int n_bits = 0;
    while (most >> n_bits) { n_bits++; }
    std::vector<uint64_t> res;
    for (const auto & v : at) {
        uint32_t x[3] = { (uint32_t) v[curve % 2], (uint32_t) v[1 - curve % 2], (uint32_t) v[2] };
        if (curve >= 2) {
            for (int b = n_bits - 1; b >= 0; b--) {
                const uint32_t lower = (1u << b) - 1;
                for (auto & y : x) {
                    if (y >> b & 1) { x[0] ^= lower; continue; }
                    const uint32_t t = (x[0] ^ y) & lower;
                    y    ^= t;
                    x[0] ^= t;
                }
            }
        }
        uint64_t number = 0;
        for (int b = n_bits - 1; b >= 0; b--) { for (uint32_t y : x) { number = number << 1 | (y >> b & 1); } }
        for (int s = 32; curve >= 2 && s > 0; s /= 2) { number ^= number >> s; } // from Gray's code
        res.push_back(number);
    }
    return res;
}

// which point stands at each place of the curve, and at which place each point stands
inline std::array<std::vector<int32_t>, 2> order_of(const std::vector<uint64_t> & numbers) {
    std::array<std::vector<int32_t>, 2> res;
    for (auto & r : res) { r.resize(numbers.size()); }
    for (size_t i = 0; i < numbers.size(); i++) { res[0][i] = (int32_t) i; }
    std::stable_sort(res[0].begin(), res[0].end(), [&](int32_t a, int32_t b) { return numbers[a] < numbers[b]; });
    for (size_t i = 0; i < numbers.size(); i++) { res[1][res[0][i]] = (int32_t) i; }
    return res;
}

// as voxel_neighbours() for a kernel of any odd side. Points in the same cube read the same one of them
inline std::vector<int32_t> neighbours_of(const std::vector<voxel> & at, int side) {
    const voxel_index index(at);
    const int n_all = side * side * side, half = side / 2;
    std::vector<int32_t> res(at.size() * n_all);
    voxel_threads(at.size(), [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            for (int k = 0; k < n_all; k++) {
                const int32_t j = index.find({ at[i][0] + k / (side * side) - half, at[i][1] + k / side % side - half, at[i][2] + k % side - half });
                res[i * n_all + k] = j < 0 ? (int32_t) at.size() : j;
            }
        }
    });
    return res;
}

// points found again by where they are
struct finder {
    finder(const std::vector<place> & at, float size) : at(at), size(size) {
        for (size_t i = 0; i < at.size(); i++) { in[cube(at[i])].push_back((int32_t) i); }
    }
    // the n nearest ones, the nearest first
    std::vector<std::pair<float, int32_t>> nearest(const place & p, size_t n) const {
        std::vector<std::pair<float, int32_t>> res;
        const voxel v = cube(p);
        n = std::min(n, at.size());
        for (int r = 0; n > 0; r++) { // what lies r cubes away is at least r - 1 cubes far
            if (res.size() >= n) {
                std::nth_element(res.begin(), res.begin() + (n - 1), res.end());
                if (res[n - 1].first <= (r - 1) * size) { break; }
            }
            if (r > 8 && (size_t) (2 * r + 1) * (2 * r + 1) * (2 * r + 1) > 4 * in.size()) { // far from all: look at each
                res.clear();
                for (size_t i = 0; i < at.size(); i++) { res.push_back({ apart(p, at[i]), (int32_t) i }); }
                break;
            }
            for (int x = -r; x <= r; x++) { for (int y = -r; y <= r; y++) { for (int z = -r; z <= r; z += std::abs(x) == r || std::abs(y) == r || r == 0 ? 1 : 2 * r) {
                const auto it = in.find({ v[0] + x, v[1] + y, v[2] + z });
                if (it != in.end()) { for (int32_t i : it->second) { res.push_back({ apart(p, at[i]), i }); } }
            } } }
        }
        std::partial_sort(res.begin(), res.begin() + n, res.end());
        res.resize(n);
        return res;
    }
private:
    const std::vector<place> & at;
    float size;
    struct hash { size_t operator()(const voxel & v) const { return (size_t) ((uint64_t) (uint32_t) v[0] * 73856093u ^ (uint64_t) (uint32_t) v[1] * 19349663u ^ (uint64_t) (uint32_t) v[2] * 83492791u); } };
    std::unordered_map<voxel, std::vector<int32_t>, hash> in;
    voxel cube(const place & p) const { return { (int32_t) std::floor(p[0] / size), (int32_t) std::floor(p[1] / size), (int32_t) std::floor(p[2] / size) }; }
};

// the cubes of a grid of n a side over -1 to 1 whose middle lies between the first and the last surface seen along at least two of the three axes
inline std::vector<voxel> inside_of(const voxel_mesh & mesh, int n) {
    std::array<std::vector<std::array<float, 2>>, 3> seen;
    const auto index = [&](float x) { return (x + 1.0f) * n / 2.0f - 0.5f; }; // the middle of the first cube is 0
    for (int axis = 0; axis < 3; axis++) {
        auto & to = seen[axis];
        to.assign((size_t) n * n, { INFINITY, -INFINITY });
        const int u = (axis + 1) % 3, v = (axis + 2) % 3;
        for (const auto & f : mesh.faces) {
            const auto & a = mesh.vertices[f[0]], & b = mesh.vertices[f[1]], & c = mesh.vertices[f[2]];
            const double au = index(a[u]), av = index(a[v]), bu = index(b[u]), bv = index(b[v]), cu = index(c[u]), cv = index(c[v]);
            const double area = (bu - au) * (cv - av) - (cu - au) * (bv - av);
            if (area == 0.0) { continue; }
            const int u0 = std::max(0, (int) std::ceil(std::min({ au, bu, cu }))), u1 = std::min(n - 1, (int) std::floor(std::max({ au, bu, cu })));
            const int v0 = std::max(0, (int) std::ceil(std::min({ av, bv, cv }))), v1 = std::min(n - 1, (int) std::floor(std::max({ av, bv, cv })));
            for (int y = v0; y <= v1; y++) { for (int x = u0; x <= u1; x++) {
                const double s = ((x - au) * (cv - av) - (cu - au) * (y - av)) / area, t = ((bu - au) * (y - av) - (x - au) * (bv - av)) / area;
                if (s < -1e-9 || t < -1e-9 || s + t > 1.0 + 1e-9) { continue; }
                const float d = (float) (a[axis] + s * (b[axis] - a[axis]) + t * (c[axis] - a[axis]));
                auto & e = to[(size_t) y * n + x];
                e[0] = std::min(e[0], d); e[1] = std::max(e[1], d);
            } }
        }
    }
    std::vector<voxel> res;
    for (int x = 0; x < n; x++) { for (int y = 0; y < n; y++) { for (int z = 0; z < n; z++) {
        const int at[3] = { x, y, z };
        int count = 0;
        for (int axis = 0; axis < 3; axis++) {
            const auto & e = seen[axis][(size_t) at[(axis + 2) % 3] * n + at[(axis + 1) % 3]];
            const float m = (at[axis] + 0.5f) * 2.0f / n - 1.0f;
            count += m >= e[0] && m <= e[1];
        }
        if (count >= 2) { res.push_back({ x, y, z }); }
    } } }
    return res;
}

// [bone][corner]: near ones much, all bones of a corner together 1. The way goes along the edges of the mesh and, three times as long, through the cubes inside it
inline std::vector<std::vector<float>> by_distance(const voxel_mesh & mesh, const std::vector<place> & joints, int n_grid = 196) {
    const size_t n = mesh.vertices.size();
    const auto cubes = inside_of(mesh, n_grid);
    const float side = 2.0f / n_grid, reach = side * 1.001f;
    std::vector<place> all = mesh.vertices;
    for (const auto & v : cubes) { all.push_back({ (v[0] + 0.5f) * side - 1.0f, (v[1] + 0.5f) * side - 1.0f, (v[2] + 0.5f) * side - 1.0f }); }

    struct line { uint32_t a, b; float way; };
    std::vector<line> lines;
    for (const auto & f : mesh.faces) { for (int i = 0; i < 3; i++) { lines.push_back({ (uint32_t) f[i], (uint32_t) f[(i + 1) % 3], apart(all[f[i]], all[f[(i + 1) % 3]]) }); } }
    const voxel_index index(cubes);
    for (size_t i = 0; i < cubes.size(); i++) {
        for (int c = 0; c < 3; c++) {
            voxel v = cubes[i];
            v[c]++;
            if (const int32_t j = index.find(v); j >= 0) { lines.push_back({ (uint32_t) (n + i), (uint32_t) (n + j), side * 3.0f }); }
        }
    }
    const finder corners(mesh.vertices, side);
    std::vector<std::pair<float, int32_t>> close(cubes.size());
    voxel_threads(cubes.size(), [&](size_t from, size_t to) { for (size_t i = from; i < to; i++) { close[i] = corners.nearest(all[n + i], 1)[0]; } });
    for (size_t i = 0; i < cubes.size(); i++) { if (close[i].first < reach) { lines.push_back({ (uint32_t) (n + i), (uint32_t) close[i].second, close[i].first }); } }
    { // corners at the same place are one: where a mesh is cut for its colours
        std::vector<uint32_t> by(n);
        for (size_t i = 0; i < n; i++) { by[i] = (uint32_t) i; }
        std::sort(by.begin(), by.end(), [&](uint32_t a, uint32_t b) { return mesh.vertices[a] < mesh.vertices[b]; });
        for (size_t i = 1; i < n; i++) { if (apart(mesh.vertices[by[i - 1]], mesh.vertices[by[i]]) < 1e-5f) { lines.push_back({ by[i - 1], by[i], 1e-6f }); } }
    }
    std::vector<uint32_t> first(all.size() + 1, 0);
    for (const auto & l : lines) { first[l.a + 1]++; first[l.b + 1]++; }
    for (size_t i = 1; i < first.size(); i++) { first[i] += first[i - 1]; }
    std::vector<std::pair<uint32_t, float>> next(lines.size() * 2);
    {
        auto at = first;
        for (const auto & l : lines) { next[at[l.a]++] = { l.b, l.way }; next[at[l.b]++] = { l.a, l.way }; }
    }
    lines.clear();
    lines.shrink_to_fit();

    const finder anywhere(all, side);
    std::vector<std::vector<float>> res(joints.size());
    std::vector<std::thread> threads;
    std::atomic<size_t> turn { 0 };
    for (size_t k = 0; k < std::min<size_t>({ joints.size(), 16, std::max(1u, std::thread::hardware_concurrency()) }); k++) {
        threads.emplace_back([&] {
            for (size_t b; (b = turn++) < joints.size(); ) {
                std::vector<float> way(all.size(), INFINITY);
                std::priority_queue<std::pair<float, uint32_t>, std::vector<std::pair<float, uint32_t>>, std::greater<>> open;
                const uint32_t start = (uint32_t) anywhere.nearest(joints[b], 1)[0].second;
                way[start] = 0.0f;
                open.push({ 0.0f, start });
                while (!open.empty()) {
                    const auto [d, i] = open.top();
                    open.pop();
                    if (d > way[i]) { continue; }
                    for (uint32_t e = first[i]; e < first[i + 1]; e++) {
                        const auto & [j, w] = next[e];
                        if (d + w < way[j]) { way[j] = d + w; open.push({ way[j], j }); }
                    }
                }
                way.resize(n);
                res[b] = std::move(way);
            }
        });
    }
    for (auto & t : threads) { t.join(); }

    float most = 0.0f;
    for (size_t i = 0; i < n; i++) {
        bool reached = false;
        for (const auto & r : res) { reached = reached || std::isfinite(r[i]); }
        if (!reached) { // a piece by itself: the three nearest joints through the air
            std::vector<std::pair<float, size_t>> d;
            for (size_t b = 0; b < joints.size(); b++) { d.push_back({ apart(joints[b], mesh.vertices[i]), b }); }
            std::sort(d.begin(), d.end());
            for (size_t k = 0; k < std::min<size_t>(3, d.size()); k++) { res[d[k].second][i] = d[k].first; }
        }
        for (const auto & r : res) { if (std::isfinite(r[i])) { most = std::max(most, r[i]); } }
    }
    for (size_t i = 0; i < n; i++) {
        float sum = 0.0f;
        for (auto & r : res) {
            const float d = std::max(std::isfinite(r[i]) ? r[i] : most, 1e-6f), x = 1.0f / (0.5f * d + 0.5f * d * d);
            sum += r[i] = x * x;
        }
        for (auto & r : res) { r[i] /= sum; }
    }
    return res;
}

// what lies far from a bone and from those that hang right on it follows others. skin, near: [bone] of one point. Only the next ones are added, from the root on: with all
// that hang on a bone the hip would be near to everything, and a forearm beside it would stay with it
inline void keep_near(float * skin, float * near_by, const std::vector<int> & parents) {
    const size_t n = parents.size();
    float sum = 0.0f;
    for (size_t b = 0; b < n; b++) { if (parents[b] >= 0) { near_by[parents[b]] += near_by[b]; } } // a parent stands before its children
    for (size_t b = 0; b < n; b++) { sum += skin[b] *= near_by[b] * near_by[b] * near_by[b]; }
    for (size_t b = 0; b < n; b++) { skin[b] = sum > 0.0f ? skin[b] / sum : near_by[b]; }
}

// from the points, [point * bones + bone], to all corners [bone][corner]: the middle one of the 7 nearest points, then once evened out along the edges of the mesh, from more to less.
// A bone counts there with all that hang on it
inline std::vector<std::vector<float>> to_corners(const voxel_mesh & mesh, const std::vector<place> & at, const std::vector<float> & skin, const std::vector<int> & parents) {
    const size_t n = mesh.vertices.size(), n_bones = parents.size();
    static constexpr float least = 0.03f, fade = 2.0f;
    std::vector<float> all(n * n_bones);
    const finder points(at, 0.03f); // suspect: a cube that holds some of 32768 points on a surface
    voxel_threads(n, [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            const auto near_ones = points.nearest(mesh.vertices[i], 7);
            std::vector<float> v(near_ones.size());
            for (size_t b = 0; b < n_bones; b++) {
                for (size_t k = 0; k < v.size(); k++) { v[k] = skin[near_ones[k].second * n_bones + b]; }
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                all[i * n_bones + b] = v[v.size() / 2];
            }
            for (size_t b = n_bones; b-- > 0; ) { if (parents[b] >= 0) { all[i * n_bones + parents[b]] += all[i * n_bones + b]; } }
        }
    });
    std::vector<float> more = all, count(n * n_bones, 1.0f);
    for (const auto & f : mesh.faces) {
        for (int k = 0; k < 6; k++) {
            const size_t a = f[k % 3], b = f[k < 3 ? (k + 1) % 3 : (k + 2) % 3];
            const float w = std::exp(-fade * apart(mesh.vertices[a], mesh.vertices[b]));
            for (size_t j = 0; j < n_bones; j++) { if (all[b * n_bones + j] < all[a * n_bones + j]) { more[b * n_bones + j] += w * all[a * n_bones + j]; count[b * n_bones + j] += w; } }
        }
    }
    std::vector<std::vector<float>> res(n_bones, std::vector<float>(n));
    for (size_t i = 0; i < n; i++) {
        float * row = &more[i * n_bones], sum = 0.0f, most = 0.0f;
        for (size_t b = 0; b < n_bones; b++) { row[b] /= count[i * n_bones + b]; }
        for (size_t b = 0; b < n_bones; b++) { if (parents[b] >= 0) { row[parents[b]] -= row[b]; } } // a parent stands before its children
        for (size_t b = 0; b < n_bones; b++) { row[b] = std::max(row[b], 0.0f); sum += row[b]; }
        for (size_t b = 0; b < n_bones; b++) { row[b] = sum > 0.0f ? row[b] / sum : b == 0 ? 1.0f : 0.0f; most = std::max(most, row[b]); }
        sum = 0.0f;
        for (size_t b = 0; b < n_bones; b++) { if (row[b] < least && most >= least) { row[b] = 0.0f; } sum += row[b]; }
        for (size_t b = 0; b < n_bones; b++) { res[b][i] = row[b] / sum; }
    }
    return res;
}

} // namespace mesh_skin
