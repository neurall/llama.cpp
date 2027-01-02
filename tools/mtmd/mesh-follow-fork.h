#pragma once

#include "mesh-move-fork.h"

// AnimateAnyMesh says where a few thousand points of a mesh go. Here: which points these are, and how the whole object follows them: by its bones when it has some, for then its limbs stay stiff,
// else corner by corner. Everything here has the second side up, as the .glb file.

namespace mesh_follow {

using body_motion::vec; using body_motion::mat;
using body_motion::operator+; using body_motion::operator-; using body_motion::operator*;
using body_motion::dot; using body_motion::length; using body_motion::cross;

constexpr int   n_frames = 16;      // that it makes at once
constexpr float fps      = 10.0f;
constexpr size_t n_points_most = 4096; // suspect: what its authors and the port of LocalAI use, more were never tried

struct hold { std::array<uint32_t, 3> of; std::array<float, 3> how_much; vec beside; }; // where a corner lies on the rough mesh, and how far from it
struct rough {
    std::vector<vec>                     points;
    std::vector<std::array<uint32_t, 3>> faces;
    std::vector<hold>                    corners; // of the object
};

// the point of a triangle that is nearest, as shares of its corners
inline std::array<float, 3> nearest_on(const vec & p, const vec & a, const vec & b, const vec & c) {
    const vec ab = b - a, ac = c - a, ap = p - a, bp = p - b, cp = p - c;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap), d3 = dot(ab, bp), d4 = dot(ac, bp), d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d1 <= 0 && d2 <= 0) { return { 1, 0, 0 }; }
    if (d3 >= 0 && d4 <= d3) { return { 0, 1, 0 }; }
    if (d6 >= 0 && d5 <= d6) { return { 0, 0, 1 }; }
    const float vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { const float v = d1 / (d1 - d3); return { 1 - v, v, 0 }; }
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { const float w = d2 / (d2 - d6); return { 1 - w, 0, w }; }
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return { 0, 1 - w, w }; }
    const float all = va + vb + vc;
    return all > 0 ? std::array<float, 3>{ va / all, vb / all, vc / all } : std::array<float, 3>{ 1, 0, 0 };
}

inline rough rough_of(const voxel_mesh & mesh, size_t n_most = n_points_most) {
    // one corner for each place, whatever colours meet there
    std::map<std::array<float, 3>, uint32_t> places;
    voxel_mesh one;
    std::vector<uint32_t> which;
    for (const auto & v : mesh.vertices) {
        const auto [it, added] = places.try_emplace(v, (uint32_t) one.vertices.size());
        if (added) { one.vertices.push_back(v); }
        which.push_back(it->second);
    }
    for (const auto & f : mesh.faces) {
        const std::array<uint32_t, 3> t = { which[f[0]], which[f[1]], which[f[2]] };
        if (t[0] != t[1] && t[1] != t[2] && t[0] != t[2]) { one.faces.push_back(t); }
    }
    if (one.faces.empty()) { throw std::runtime_error("the object has no surface"); }
    rough res;
    for (size_t n = 2 * n_most;; n = n * 3 / 4) {
        voxel_mesh less = one;
        std::vector<float> looks(6 * less.vertices.size(), 0.0f);
        if (one.vertices.size() > n_most) { mesh_fewer(less, looks, n); }
        std::vector<int> used(less.vertices.size(), -1);
        res = {};
        for (const auto & f : less.faces) {
            std::array<uint32_t, 3> t;
            for (int c = 0; c < 3; c++) {
                int & u = used[f[c]];
                if (u < 0) { u = (int) res.points.size(); res.points.push_back(glb_file::glb_axes(less.vertices[f[c]])); }
                t[c] = (uint32_t) u;
            }
            res.faces.push_back(t);
        }
        if (res.faces.empty()) { throw std::runtime_error("the object is made of too many loose parts to move it"); }
        if (res.points.size() <= n_most) { break; }
    }
    struct ball { vec at; float r; };
    std::vector<ball> balls;
    for (const auto & f : res.faces) {
        const vec & a = res.points[f[0]], & b = res.points[f[1]], & c = res.points[f[2]], m = (a + b + c) * (1.0f / 3);
        balls.push_back({ m, std::max({ length(a - m), length(b - m), length(c - m) }) });
    }
    res.corners.resize(mesh.vertices.size());
    voxel_threads(mesh.vertices.size(), [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            const vec p = glb_file::glb_axes(mesh.vertices[i]);
            float least = std::numeric_limits<float>::max();
            for (size_t k = 0; k < balls.size(); k++) {
                const vec away = p - balls[k].at;
                const float far_most = least + balls[k].r;
                if (dot(away, away) > far_most * far_most) { continue; }
                const auto & f = res.faces[k];
                const auto w = nearest_on(p, res.points[f[0]], res.points[f[1]], res.points[f[2]]);
                const vec beside = p - (res.points[f[0]] * w[0] + res.points[f[1]] * w[1] + res.points[f[2]] * w[2]);
                if (const float d = length(beside); d < least) { least = d; res.corners[i] = { f, w, beside }; }
            }
        }
    });
    return res;
}
inline std::vector<vec> corners_at(const rough & r, const std::vector<vec> & points) { // where the corners are when the points are there
    std::vector<vec> res;
    res.reserve(r.corners.size());
    for (const auto & h : r.corners) { res.push_back(points[h.of[0]] * h.how_much[0] + points[h.of[1]] * h.how_much[1] + points[h.of[2]] * h.how_much[2] + h.beside); }
    return res;
}

// who shares an edge with whom, as what is added to an attention: 0 for them, too little for all others. [n, n]
inline std::vector<uint8_t> strangers_of(const rough & r) {
    const size_t n = r.points.size();
    std::vector<uint8_t> res(n * n, 1);
    for (const auto & f : r.faces) { for (int c = 0; c < 3; c++) { const size_t a = f[c], b = f[(c + 1) % 3]; res[a * n + b] = res[b * n + a] = 0; } }
    return res;
}

// n rows that are far from each other, the first one is given
inline std::vector<int32_t> far_apart(const std::vector<float> & rows, size_t width, size_t n) {
    const size_t n_all = rows.size() / width;
    std::vector<int32_t> res = { 0 };
    std::vector<float> least(n_all, std::numeric_limits<float>::max());
    while (res.size() < std::min(n, n_all)) {
        const float * last = &rows[res.back() * width];
        voxel_threads(n_all, [&](size_t from, size_t to) {
            for (size_t i = from; i < to; i++) {
                float d = 0;
                for (size_t c = 0; c < width; c++) { const float x = rows[i * width + c] - last[c]; d += x * x; }
                least[i] = std::min(least[i], d);
            }
        });
        res.push_back((int32_t) (std::max_element(least.begin(), least.end()) - least.begin()));
    }
    return res;
}

// the turn that brings points nearest to where they went. s: sums of (where it went) x (where it was), row by row. guess: where to begin
inline mat turn_from(const mat & s, const mat & guess) {
    const float n[4][4] = { // of a quaternion x, y, z, w
        { s[0] - s[4] - s[8], s[1] + s[3], s[2] + s[6], s[7] - s[5] },
        { s[1] + s[3], s[4] - s[0] - s[8], s[5] + s[7], s[2] - s[6] },
        { s[2] + s[6], s[5] + s[7], s[8] - s[0] - s[4], s[3] - s[1] },
        { s[7] - s[5], s[2] - s[6], s[3] - s[1], s[0] + s[4] + s[8] } };
    float most = 0;
    for (const auto & row : n) { most = std::max(most, std::fabs(row[0]) + std::fabs(row[1]) + std::fabs(row[2]) + std::fabs(row[3])); }
    if (!(most > 0)) { return guess; }
    auto q = body_motion::quaternion(guess);
    for (float & x : q) { x += 1e-3f; } // never exactly across the answer
    for (int i = 0; i < 300; i++) {
        std::array<float, 4> to;
        float len = 0, moved = 0;
        for (int r = 0; r < 4; r++) {
            to[r] = q[r] * most;
            for (int c = 0; c < 4; c++) { to[r] += n[r][c] * q[c]; }
            len += to[r] * to[r];
        }
        len = std::sqrt(len);
        for (int r = 0; r < 4; r++) { to[r] /= len; moved += std::fabs(to[r] - q[r]); }
        q = to;
        if (moved < 1e-7f) { break; }
    }
    return body_motion::turn_of(q[0], q[1], q[2], q[3]);
}

// frames: where each corner of the object is. The bones turn so that they come nearest to it and keep their lengths
inline mesh_move::moves bones_follow(const mesh_move::skeleton & s, const std::vector<std::vector<vec>> & frames) {
    const size_t n_bones = s.at.size();
    std::vector<vec>   was(n_bones, { 0, 0, 0 });
    std::vector<float> weight(n_bones, 0.0f), size(n_bones, 0.0f);
    for (size_t v = 0; v < s.corners.size(); v++) { for (const auto & [j, w] : s.holds[v]) { was[j] = was[j] + s.corners[v] * w; weight[j] += w; } }
    for (size_t j = 0; j < n_bones; j++) { if (weight[j] > 0) { was[j] = was[j] * (1 / weight[j]); } }
    for (size_t v = 0; v < s.corners.size(); v++) { for (const auto & [j, w] : s.holds[v]) { const vec d = s.corners[v] - was[j]; size[j] += w * dot(d, d); } }
    mesh_move::moves res;
    for (const auto & frame : frames) {
        std::vector<vec> is(n_bones, { 0, 0, 0 });
        std::vector<mat> sums(n_bones, mat{});
        for (size_t v = 0; v < frame.size(); v++) { for (const auto & [j, w] : s.holds[v]) { is[j] = is[j] + frame[v] * w; } }
        for (size_t j = 0; j < n_bones; j++) { if (weight[j] > 0) { is[j] = is[j] * (1 / weight[j]); } }
        for (size_t v = 0; v < frame.size(); v++) {
            for (const auto & [j, w] : s.holds[v]) {
                if (!(w > 0)) { continue; }
                const vec a = frame[v] - is[j], b = s.corners[v] - was[j];
                for (int r = 0; r < 3; r++) { for (int c = 0; c < 3; c++) { sums[j][3 * r + c] += w * a[r] * b[c]; } }
            }
        }
        std::vector<mat> turns;
        std::vector<vec> at;
        for (size_t j = 0; j < n_bones; j++) {
            const int up = s.parents[j];
            const mat above = up < 0 ? body_motion::same : turns[up];
            mat sum = sums[j];
            for (int c = 0; c < 9; c++) { sum[c] += (0.02f * size[j] + 1e-12f) * above[c]; } // suspect: what its corners leave open, a thin limb about its own length, it does as the bone that holds it
            turns.push_back(turn_from(sum, above));
            at.push_back(up < 0 ? s.at[j] : at[up] + above * (s.at[j] - s.at[up]));
        }
        vec off = { 0, 0, 0 };
        for (size_t v = 0; v < frame.size(); v++) {
            vec made = { 0, 0, 0 };
            float all = 0;
            for (const auto & [j, w] : s.holds[v]) { if (w > 0) { made = made + (at[j] + turns[j] * (s.corners[v] - s.at[j])) * w; all += w; } }
            if (all > 0) { off = off + frame[v] - made * (1 / all); }
        }
        res.times.push_back(res.times.size() / fps);
        res.hips.push_back(at[0] + off * (1.0f / std::max<size_t>(1, frame.size())));
        res.turns.push_back(std::move(turns));
    }
    return res;
}

// the object with its corners at other places in each frame
// shortcut: light falls on it as if it had not moved, for the way that its surface looks stays; give each frame normals too when that shows
inline bool write_corners(const glb_file & object, const std::vector<std::vector<vec>> & frames, const std::string & out) {
    return object.write_changed(out, [&](nlohmann::json & about, const glb_file::adder & add) {
        using json = nlohmann::json;
        const size_t n = frames.size();
        std::vector<float> times, shares(n * n, 0.0f);
        for (size_t f = 0; f < n; f++) { times.push_back(f / fps); shares[f * n + f] = 1.0f; }
        const size_t i_times = add(times.data(), n * sizeof(float), 5126, "SCALAR", n), i_shares = add(shares.data(), shares.size() * sizeof(float), 5126, "SCALAR", shares.size());
        about["accessors"][i_times]["min"] = { times.front() };
        about["accessors"][i_times]["max"] = { times.back() };
        json samplers = json::array({ { { "input", i_times }, { "output", i_shares }, { "interpolation", "LINEAR" } } }), channels = json::array();
        std::map<size_t, size_t> meshes; // of a node: its own copy
        for (const auto & p : object.pieces) {
            if (!meshes.count(p.node)) {
                json copy = about["meshes"][p.mesh];
                copy["weights"] = std::vector<float>(n, 0.0f);
                for (auto & part : copy["primitives"]) { part.erase("targets"); }
                about["meshes"].push_back(copy);
                meshes[p.node] = about["meshes"].size() - 1;
                about["nodes"][p.node]["mesh"] = about["meshes"].size() - 1;
                about["nodes"][p.node].erase("weights");
                channels.push_back({ { "sampler", 0 }, { "target", { { "node", p.node }, { "path", "weights" } } } });
            }
            // a way in the scene becomes one in the space of the mesh
            const auto & t = object.stands.at(p.node);
            const vec x = { t[0], t[1], t[2] }, y = { t[4], t[5], t[6] }, z = { t[8], t[9], t[10] };
            const float det = dot(x, cross(y, z));
            if (!(std::fabs(det) > 1e-30f)) { throw std::runtime_error("a part of the object has no size"); }
            const vec back[3] = { cross(y, z) * (1 / det), cross(z, x) * (1 / det), cross(x, y) * (1 / det) };
            json targets = json::array();
            for (const auto & frame : frames) {
                std::vector<vec> ways(p.n);
                vec least = { 0, 0, 0 }, most = least;
                for (size_t v = 0; v < p.n; v++) {
                    const vec d = frame[p.first + v] - glb_file::glb_axes(object.mesh.vertices[p.first + v]);
                    for (int c = 0; c < 3; c++) { ways[v][c] = dot(back[c], d); least[c] = v ? std::min(least[c], ways[v][c]) : ways[v][c]; most[c] = v ? std::max(most[c], ways[v][c]) : ways[v][c]; }
                }
                const size_t i = add(ways.data(), ways.size() * sizeof(vec), 5126, "VEC3", p.n);
                about["accessors"][i]["min"] = least;
                about["accessors"][i]["max"] = most;
                targets.push_back({ { "POSITION", i } });
            }
            about["meshes"][meshes[p.node]]["primitives"][p.primitive]["targets"] = targets;
        }
        about["animations"] = json::array({ { { "name", "motion" }, { "samplers", samplers }, { "channels", channels } } });
    });
}

inline bool write(const glb_file & object, const rough & r, const std::vector<std::vector<vec>> & points, const std::string & out) {
    std::vector<std::vector<vec>> frames;
    for (const auto & p : points) { frames.push_back(corners_at(r, p)); }
    bool bones = object.about.contains("skins");
    for (const auto & p : object.pieces) { bones = bones && object.about.at("nodes").at(p.node).contains("skin"); } // a part without them would stay behind
    if (!bones) { return write_corners(object, frames, out); }
    const auto s = mesh_move::skeleton_of(object);
    return mesh_move::write_moves(object, s, bones_follow(s, frames), 0, out);
}

} // namespace mesh_follow
