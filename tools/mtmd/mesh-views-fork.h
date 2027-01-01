#pragma once

#include "voxel-mesh-fork.h"

#include <queue>

// Six pictures of a mesh that say where its surface lies, and colours of such pictures brought back to its corners.

// how a camera lies: what is right, up and behind it. Front, right, back, left, from above, from below; the front is at +x and up is +z.
// The one above sees the front at its upper border, the one below at its left: as the renderer turned them that the network learned from
struct mesh_camera { float right[3], up[3], back[3]; };

inline constexpr mesh_camera mesh_cameras[6] = {
    { {  0,  1, 0 }, { 0,  0, 1 }, {  1,  0,  0 } },
    { { -1,  0, 0 }, { 0,  0, 1 }, {  0,  1,  0 } },
    { {  0, -1, 0 }, { 0,  0, 1 }, { -1,  0,  0 } },
    { {  1,  0, 0 }, { 0,  0, 1 }, {  0, -1,  0 } },
    { { -1,  0, 0 }, { 0, -1, 0 }, {  0,  0,  1 } },
    { { -1,  0, 0 }, { 0,  1, 0 }, {  0,  0, -1 } },
};

// those of Hunyuan3D, which see the front at the lower border from above and from below
inline constexpr mesh_camera mesh_cameras_low[6] = {
    mesh_cameras[0], mesh_cameras[1], mesh_cameras[2], mesh_cameras[3],
    { {  0,  1, 0 }, { -1, 0, 0 }, {  0,  0,  1 } },
    { {  0, -1, 0 }, { -1, 0, 0 }, {  0,  0, -1 } },
};

struct mesh_view {
    int side = 0;
    std::vector<float> place;  // 3 values a pixel, all 0: no surface
    std::vector<float> normal; // of its triangle, from 0 to 1 a value and then of length 1, as the network knows it
    std::vector<float> flat;   // the same turned to the camera, as it is
    std::vector<float> depth;  // 1 near, 0: no surface
    std::vector<float> facing; // 1: it looks at the camera, 0: away
};

inline float mesh_dot(const float * a, const float * b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// the mesh with its front at +x, in the middle of a cube of 1. mesh: up is z, its front at -y
inline voxel_mesh mesh_before_cameras(voxel_mesh mesh) {
    for (auto & v : mesh.vertices) { v = { -v[1], v[0], v[2] }; }
    mesh_fit(mesh, 1.0f);
    return mesh;
}

// mesh: as mesh_before_cameras gives it. Parallel rays through the middle of each pixel, the square they cross has a side of 1
inline mesh_view mesh_seen(const voxel_mesh & mesh, const std::vector<std::array<float, 3>> & normals, const mesh_camera & camera, int side) {
    static constexpr float away = 1.5f, reach = 1.7320508f; // of the camera, and how far the depth is told before and behind the middle
    mesh_view res;
    res.side = side;
    const size_t n = (size_t) side * side;
    std::vector<float>    near_(n, -INFINITY); // along `back`
    std::vector<uint32_t> face(n, UINT32_MAX);
    std::vector<std::array<float, 2>> part(n); // of its second and third corner
    std::vector<std::array<float, 3>> at(mesh.vertices.size());
    voxel_threads(at.size(), [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            const float * v = mesh.vertices[i].data();
            at[i] = { (mesh_dot(camera.right, v) + 0.5f) * side - 0.5f, (0.5f - mesh_dot(camera.up, v)) * side - 0.5f, mesh_dot(camera.back, v) };
        }
    });
    for (size_t f = 0; f < mesh.faces.size(); f++) {
        const auto & a = at[mesh.faces[f][0]], & b = at[mesh.faces[f][1]], & c = at[mesh.faces[f][2]];
        const double area = ((double) b[0] - a[0]) * ((double) c[1] - a[1]) - ((double) c[0] - a[0]) * ((double) b[1] - a[1]);
        if (std::fabs(area) < 1e-12) { continue; }
        const int x0 = std::max(0, (int) std::ceil(std::min({ a[0], b[0], c[0] }))), x1 = std::min(side - 1, (int) std::floor(std::max({ a[0], b[0], c[0] })));
        const int y0 = std::max(0, (int) std::ceil(std::min({ a[1], b[1], c[1] }))), y1 = std::min(side - 1, (int) std::floor(std::max({ a[1], b[1], c[1] })));
        for (int y = y0; y <= y1; y++) { for (int x = x0; x <= x1; x++) {
            const double q = (((double) x - a[0]) * ((double) c[1] - a[1]) - ((double) c[0] - a[0]) * ((double) y - a[1])) / area;
            const double r = (((double) b[0] - a[0]) * ((double) y - a[1]) - ((double) x - a[0]) * ((double) b[1] - a[1])) / area;
            if (q < -1e-7 || r < -1e-7 || q + r > 1.0 + 1e-7) { continue; }
            const float z = (float) (a[2] + q * (b[2] - a[2]) + r * (c[2] - a[2]));
            const size_t i = (size_t) y * side + x;
            if (z > near_[i]) { near_[i] = z; face[i] = (uint32_t) f; part[i] = { (float) q, (float) r }; }
        } }
    }
    res.place.assign(3 * n, 0.0f);
    res.normal.assign(3 * n, 0.0f);
    res.flat.assign(3 * n, 0.0f);
    res.depth.assign(n, 0.0f);
    res.facing.assign(n, 0.0f);
    const float front = *std::max_element(near_.begin(), near_.end());
    const bool bare = std::find(face.begin(), face.end(), UINT32_MAX) != face.end();
    float last = INFINITY;
    for (size_t i = 0; i < n; i++) { if (face[i] != UINT32_MAX) { last = std::min(last, near_[i]); } }
    if (bare) { last = -reach; }
    voxel_threads(n, [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            if (face[i] == UINT32_MAX) { continue; }
            const auto & f = mesh.faces[face[i]];
            const float weights[3] = { 1.0f - part[i][0] - part[i][1], part[i][0], part[i][1] };
            float p[3] = {}, soft[3] = {}, hard[3], u[3], w[3];
            for (int k = 0; k < 3; k++) {
                u[k] = mesh.vertices[f[1]][k] - mesh.vertices[f[0]][k];
                w[k] = mesh.vertices[f[2]][k] - mesh.vertices[f[0]][k];
                for (int j = 0; j < 3; j++) { p[k] += weights[j] * mesh.vertices[f[j]][k]; soft[k] += weights[j] * normals[f[j]][k]; }
            }
            hard[0] = u[1] * w[2] - u[2] * w[1]; hard[1] = u[2] * w[0] - u[0] * w[2]; hard[2] = u[0] * w[1] - u[1] * w[0];
            const float turn = mesh_dot(hard, camera.back) < 0.0f ? -1.0f : 1.0f; // the side that is seen counts
            const float n_hard = turn / std::max(std::sqrt(mesh_dot(hard, hard)), 1e-20f), n_soft = turn / std::max(std::sqrt(mesh_dot(soft, soft)), 1e-20f);
            float mapped[3], to[3];
            for (int k = 0; k < 3; k++) { mapped[k] = 0.5f * hard[k] * n_hard + 0.5f; to[k] = (away * camera.back[k] - p[k]) * n_soft; }
            const float length = std::sqrt(mesh_dot(mapped, mapped)) + 1e-6f;
            for (int k = 0; k < 3; k++) { res.place[3 * i + k] = p[k]; res.normal[3 * i + k] = mapped[k] / length; res.flat[3 * i + k] = hard[k] * n_hard; }
            res.facing[i] = std::clamp(0.5f * mesh_dot(soft, to) + 0.5f, 0.0f, 1.0f);
            res.depth[i]  = front > last ? (near_[i] - last) / (front - last) : 0.0f;
        }
    });
    return res;
}

// how far what a picture shows at a pixel is to be believed: not where the surface is seen from the side, nor near its border, nor where something before it ends
inline std::vector<float> mesh_trust(const mesh_view & view, float most_degrees) {
    static constexpr int   wide = 4, narrow = 1;       // pixels around a border, and on the side that lies before it
    static constexpr float jump = 25.0f / 4.0f / 255.0f; // of the depth between two pixels
    const int n = view.side;
    const float least = std::cos(most_degrees * 3.14159265f / 180.0f);
    std::vector<float> res(view.facing);
    for (float & v : res) { if (v < least) { v = 0.0f; } }
    for (int y = 0; y < n; y++) { for (int x = 0; x < n; x++) {
        const float d = view.depth[(size_t) y * n + x];
        for (const auto & to : { std::array<int, 2>{ 1, 0 }, std::array<int, 2>{ 0, 1 } }) {
            const int u = x + to[0], v = y + to[1];
            if (u >= n || v >= n) { continue; }
            const float e = view.depth[(size_t) v * n + u];
            if (std::fabs(d - e) < jump && (d == 0.0f) == (e == 0.0f)) { continue; }
            const bool bare = d == 0.0f || e == 0.0f;
            for (int b = y - wide; b <= v + wide; b++) { for (int a = x - wide; a <= u + wide; a++) {
                if (a < 0 || b < 0 || a >= n || b >= n) { continue; }
                const size_t i = (size_t) b * n + a;
                const bool beside = a >= x - narrow && a <= u + narrow && b >= y - narrow && b <= v + narrow, behind = view.depth[i] < 0.5f * (d + e);
                if (bare || beside || behind) { res[i] = 0.0f; }
            } }
        }
    } }
    return res;
}

// mesh: as mesh_before_cameras gives it. pictures: one a camera, 5 values from 0 to 1 a pixel: red, green, blue, metal, rough; as large as the views. looks: 6 values a corner. How many corners a picture shows
inline size_t mesh_paint(const voxel_mesh & mesh, const std::vector<mesh_view> & views, const std::vector<std::vector<float>> & pictures, std::vector<float> & looks, const mesh_camera * cameras = mesh_cameras) {
    static constexpr int   n_values = 5, n_views = 6;
    static constexpr float differ = 0.25f; // pictures that tell colours further apart are not mixed
    const size_t n = mesh.vertices.size();
    std::vector<std::array<float, n_values>> colour(n * n_views), made(n);
    std::vector<float> trust(n * n_views, 0.0f);
    for (int k = 0; k < n_views; k++) {
        const mesh_view & view = views[k];
        const int side = view.side;
        const std::vector<float> sure = mesh_trust(view, k < 4 ? 55.0f : 95.0f);
        std::vector<float> steps; // how far the surface goes from pixel to pixel
        auto shown = [&](size_t i) { return view.depth[i] > 0.0f; };
        for (int y = 0; y < side; y++) { for (int x = 0; x < side; x++) {
            const size_t i = (size_t) y * side + x;
            for (const size_t j : { x + 1 < side ? i + 1 : i, y + 1 < side ? i + side : i }) {
                if (j == i || !shown(i) || !shown(j)) { continue; }
                float d[3];
                for (int c = 0; c < 3; c++) { d[c] = view.place[3 * i + c] - view.place[3 * j + c]; }
                const float length = std::sqrt(mesh_dot(d, d));
                if (length < 0.05f) { steps.push_back(length); }
            }
        } }
        float near_ = 0.002f;
        if (!steps.empty()) {
            auto mid = steps.begin() + (ptrdiff_t) ((steps.size() - 1) * 95 / 100);
            std::nth_element(steps.begin(), mid, steps.end());
            near_ = std::max(near_, 2.0f * *mid);
        }
        voxel_threads(n, [&](size_t from, size_t to) {
            for (size_t i = from; i < to; i++) {
                const float * v = mesh.vertices[i].data();
                const float x = (mesh_dot(cameras[k].right, v) + 0.5f) * side - 0.5f, y = (0.5f - mesh_dot(cameras[k].up, v)) * side - 0.5f;
                const int x0 = (int) std::floor(x), y0 = (int) std::floor(y);
                float p[3] = {}, t = 0.0f;
                std::array<float, n_values> c = {};
                for (int b = 0; b < 2; b++) { for (int a = 0; a < 2; a++) {
                    const int u = x0 + a, w = y0 + b;
                    if (u < 0 || w < 0 || u >= side || w >= side) { continue; }
                    const float share = (a ? x - x0 : 1.0f - (x - x0)) * (b ? y - y0 : 1.0f - (y - y0));
                    const size_t j = (size_t) w * side + u;
                    for (int q = 0; q < 3; q++) { p[q] += share * view.place[3 * j + q]; }
                    for (int q = 0; q < n_values; q++) { c[q] += share * pictures[k][n_values * j + q]; }
                    t += share * sure[j];
                } }
                const float d[3] = { p[0] - v[0], p[1] - v[1], p[2] - v[2] };
                if (t <= 0.0f || std::sqrt(mesh_dot(d, d)) > near_) { continue; }
                const float s = std::pow(std::pow(std::min(t, 1.0f), 4.0f), 5.0f), r = std::pow(1.0f - std::pow(std::min(t, 1.0f), 4.0f), 5.0f);
                trust[i * n_views + k]  = std::max(s / (s + r), 1e-20f);
                colour[i * n_views + k] = c;
            }
        });
    }
    // a picture that shows almost nothing new is left out
    std::vector<uint8_t> known(n, 0), apart(n, 0);
    for (int k = 0; k < n_views; k++) {
        size_t n_shown = 0, n_old = 0;
        for (size_t i = 0; i < n; i++) { if (trust[i * n_views + k] > 0.0f) { n_shown++; n_old += known[i]; } }
        const bool skip = n_shown == 0 || n_old > n_shown / 100 * 99;
        for (size_t i = 0; i < n; i++) { if (skip) { trust[i * n_views + k] = 0.0f; } else if (trust[i * n_views + k] > 0.0f) { known[i] = 1; } }
    }
    size_t n_known = 0;
    for (size_t i = 0; i < n; i++) {
        if (!known[i]) { continue; }
        n_known++;
        float sum = 0.0f;
        for (int k = 0; k < n_views; k++) { sum += trust[i * n_views + k]; }
        for (int k = 0; k < n_views; k++) {
            const float t = trust[i * n_views + k];
            for (int q = 0; q < n_values; q++) { made[i][q] += t / sum * colour[i * n_views + k][q]; }
            for (int j = 0; t > 0.0f && j < k; j++) {
                if (trust[i * n_views + j] <= 0.0f) { continue; }
                float d[3];
                for (int q = 0; q < 3; q++) { d[q] = colour[i * n_views + k][q] - colour[i * n_views + j][q]; }
                if (std::sqrt(mesh_dot(d, d)) >= differ) { apart[i] = 1; }
            }
        }
    }
    std::vector<uint32_t> first(n + 1, 0), beside; // the corners each corner has a line to
    for (const auto & f : mesh.faces) { for (int k = 0; k < 3; k++) { first[f[k] + 1] += 2; } }
    for (size_t i = 0; i < n; i++) { first[i + 1] += first[i]; }
    beside.resize(first[n]);
    std::vector<uint32_t> fill(first.begin(), first.end() - 1);
    for (const auto & f : mesh.faces) { for (int k = 0; k < 3; k++) { beside[fill[f[k]]++] = f[(k + 1) % 3]; beside[fill[f[k]]++] = f[(k + 2) % 3]; } }
    // one picture wins all of a place where they differ
    for (size_t i = 0; i < n; i++) {
        if (apart[i] != 1) { continue; }
        std::vector<uint32_t> all = { (uint32_t) i };
        apart[i] = 2;
        double sum[n_views] = {};
        for (size_t j = 0; j < all.size(); j++) {
            for (int k = 0; k < n_views; k++) { sum[k] += (k < 4 ? 1.0 : 0.5) * trust[all[j] * (size_t) n_views + k]; }
            for (uint32_t e = first[all[j]]; e < first[all[j] + 1]; e++) { if (apart[beside[e]] == 1) { apart[beside[e]] = 2; all.push_back(beside[e]); } }
        }
        const int best = (int) (std::max_element(sum, sum + n_views) - sum);
        for (uint32_t v : all) { if (trust[v * (size_t) n_views + best] > 0.0f) { made[v] = colour[v * (size_t) n_views + best]; } }
    }
    // the others take the colour of the nearest corner that is known, along the surface; then they are mixed with those beside them
    std::vector<float> way(n, INFINITY);
    std::priority_queue<std::pair<float, uint32_t>, std::vector<std::pair<float, uint32_t>>, std::greater<>> next;
    std::array<double, n_values> mean = {};
    for (size_t i = 0; i < n; i++) { if (known[i]) { way[i] = 0.0f; next.push({ 0.0f, (uint32_t) i }); for (int q = 0; q < n_values; q++) { mean[q] += made[i][q] / n_known; } } }
    while (!next.empty()) {
        const auto [way_to, v] = next.top();
        next.pop();
        if (way_to > way[v]) { continue; }
        for (uint32_t e = first[v]; e < first[v + 1]; e++) {
            const uint32_t w = beside[e];
            float d[3];
            for (int c = 0; c < 3; c++) { d[c] = mesh.vertices[v][c] - mesh.vertices[w][c]; }
            const float there = way_to + std::sqrt(mesh_dot(d, d));
            if (there < way[w]) { way[w] = there; made[w] = made[v]; next.push({ there, w }); }
        }
    }
    for (size_t i = 0; i < n; i++) { if (way[i] == INFINITY) { for (int q = 0; q < n_values; q++) { made[i][q] = n_known ? (float) mean[q] : 0.5f; } } }
    for (int round = 0; round < 20; round++) { // suspect: 20 rounds, as far as the borders between two colours are to be seen
        std::vector<std::array<float, n_values>> now(made);
        voxel_threads(n, [&](size_t from, size_t to) {
            for (size_t i = from; i < to; i++) {
                if (known[i] || first[i + 1] == first[i]) { continue; }
                std::array<float, n_values> sum = {};
                for (uint32_t e = first[i]; e < first[i + 1]; e++) { for (int q = 0; q < n_values; q++) { sum[q] += made[beside[e]][q]; } }
                for (int q = 0; q < n_values; q++) { now[i][q] = sum[q] / (first[i + 1] - first[i]); }
            }
        });
        made.swap(now);
    }
    looks.resize(6 * n);
    for (size_t i = 0; i < n; i++) { for (int q = 0; q < n_values; q++) { looks[6 * i + q] = made[i][q]; } looks[6 * i + 5] = 1.0f; }
    return n_known;
}
