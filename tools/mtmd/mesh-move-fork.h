#pragma once

#include "body-motion-fork.h"
#include "mesh-bones-fork.h"

#include <sstream>

// The motion of one figure with bones on the bones of another one. The limbs of both are found by where the joints are, for no two skeletons have the same joints or names.
// Everything here has the second side up, as the .glb file.

namespace mesh_move {

using body_motion::vec; using body_motion::mat;
using body_motion::operator+; using body_motion::operator-; using body_motion::operator*;
using body_motion::dot; using body_motion::length; using body_motion::cross; using body_motion::unit; using body_motion::turn_about; using body_motion::turned_back;

struct skeleton { // as the bones took hold of the corners, whatever pose the file shows
    std::vector<size_t> nodes;
    std::vector<int>    parents; // -1, or one that stands before it
    std::vector<vec>    at;
    std::vector<mat>    turns;
    std::vector<vec>    corners;
    std::vector<std::array<std::pair<int, float>, 4>> holds;
};
struct limb { int upper, lower, end; }; // thigh, shin, foot, or upper arm, forearm, hand (-1: none)
struct figure {
    std::array<limb, 2> legs, arms; // the left one first
    bool                has_arms;
    std::vector<int>    spine;      // from the hips to the top of the head, without the hips
    int                 hips;
    vec                 ahead;
    float               floor, shoulders;
};
struct moves {
    std::vector<float>            times;
    std::vector<std::vector<mat>> turns; // in the world, by frame and joint
    std::vector<vec>              hips;
    std::vector<vec>              first; // each joint as the first picture of the clip shows it: across, up, how sure. None: not from a clip
};

inline skeleton skeleton_of(const glb_file & f) {
    const auto & about = f.about;
    const glb_file::piece * first = nullptr;
    for (const auto & p : f.pieces) { if (!first && about.at("nodes").at(p.node).contains("skin")) { first = &p; } }
    if (!first) { throw std::runtime_error("the object has no bones: give it some first, with rig"); }
    const auto & skin = about.at("skins").at(about.at("nodes").at(first->node).at("skin").get<size_t>());
    const auto named = skin.at("joints").get<std::vector<size_t>>();
    const size_t n = named.size(), n_nodes = about.at("nodes").size();
    std::vector<int> up(n_nodes, -1);
    for (size_t i = 0; i < n_nodes; i++) { for (const auto & c : about["nodes"][i].value("children", nlohmann::json::array())) { up.at(c.get<size_t>()) = (int) i; } }
    std::map<size_t, size_t> which;
    for (size_t i = 0; i < n; i++) { which[named[i]] = i; }
    // each one behind the joint that holds it
    std::vector<size_t> order;
    std::vector<int> holder(n, -1), place(n, -1);
    for (size_t i = 0; i < n; i++) {
        int j = up.at(named[i]);
        for (size_t k = 0; j >= 0 && !which.count(j) && k < n_nodes; k++) { j = up[j]; }
        if (j >= 0 && which.count(j)) { holder[i] = (int) which[j]; }
    }
    for (bool more = true; more;) {
        more = false;
        for (size_t i = 0; i < n; i++) { if (place[i] < 0 && (holder[i] < 0 || place[holder[i]] >= 0)) { place[i] = (int) order.size(); order.push_back(i); more = true; } }
    }
    if (order.size() != n || n == 0) { throw std::runtime_error("the bones of the object hold each other"); }
    const auto back = f.values_of(skin.at("inverseBindMatrices"), "MAT4");
    if (back.type != 5126 || back.n < n) { throw std::runtime_error("the .glb file keeps its bones in a way that is not supported"); }
    const auto & stands = f.stands.at(first->node);
    skeleton res;
    for (size_t i : order) {
        float m[16];
        std::memcpy(m, back.at + i * back.step, sizeof(m));
        // the joint in the space of the mesh is this matrix backwards
        const mat a = { m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10] };
        const float det = dot({ a[0], a[1], a[2] }, cross({ a[3], a[4], a[5] }, { a[6], a[7], a[8] }));
        if (!(std::fabs(det) > 1e-30f)) { throw std::runtime_error("the .glb file has a bone without a size"); }
        const vec x = cross({ a[3], a[4], a[5] }, { a[6], a[7], a[8] }) * (1 / det), y = cross({ a[6], a[7], a[8] }, { a[0], a[1], a[2] }) * (1 / det), z = cross({ a[0], a[1], a[2] }, { a[3], a[4], a[5] }) * (1 / det);
        const mat s = { stands[0], stands[4], stands[8], stands[1], stands[5], stands[9], stands[2], stands[6], stands[10] };
        const mat whole = s * mat{ x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2] };
        const vec c0 = unit({ whole[0], whole[3], whole[6] }), c1 = unit(vec{ whole[1], whole[4], whole[7] } - c0 * dot(c0, { whole[1], whole[4], whole[7] })), c2 = cross(c0, c1);
        res.nodes.push_back(named[i]);
        res.parents.push_back(holder[i] < 0 ? -1 : place[holder[i]]);
        res.turns.push_back({ c0[0], c1[0], c2[0], c0[1], c1[1], c2[1], c0[2], c1[2], c2[2] });
        res.at.push_back(whole * vec{ -m[12], -m[13], -m[14] } + vec{ stands[12], stands[13], stands[14] });
    }
    for (const auto & v : f.mesh.vertices) { res.corners.push_back(glb_file::glb_axes(v)); }
    res.holds.assign(res.corners.size(), { { { 0, 1.0f }, { 0, 0.0f }, { 0, 0.0f }, { 0, 0.0f } } });
    for (const auto & p : f.pieces) {
        const auto & node = about.at("nodes").at(p.node);
        const auto & has = about.at("meshes").at(p.mesh).at("primitives").at(p.primitive).at("attributes");
        if (!node.contains("skin") || !has.contains("JOINTS_0") || !has.contains("WEIGHTS_0")) { continue; }
        const auto own = about.at("skins").at(node.at("skin").get<size_t>()).at("joints").get<std::vector<size_t>>();
        const auto of = f.values_of(has.at("JOINTS_0"), "VEC4"), weight = f.values_of(has.at("WEIGHTS_0"), "VEC4");
        if (of.n < p.n || weight.n < p.n) { throw std::runtime_error("the .glb file points outside of itself"); }
        for (size_t v = 0; v < p.n; v++) {
            for (int c = 0; c < 4; c++) {
                const char * a = of.at + v * of.step, * b = weight.at + v * weight.step;
                uint16_t j = (uint8_t) a[of.type == 5121 ? c : 0], w16 = 0;
                float w = 0;
                if (of.type != 5121) { std::memcpy(&j, a + 2 * c, 2); }
                if (weight.type == 5126) { std::memcpy(&w, b + 4 * c, 4); } else if (weight.type == 5121) { w = (uint8_t) b[c] / 255.0f; } else { std::memcpy(&w16, b + 2 * c, 2); w = w16 / 65535.0f; }
                const auto it = w > 0 ? which.find(own.at(j)) : which.end();
                res.holds[p.first + v][c] = { it == which.end() ? 0 : place[it->second], it == which.end() ? 0.0f : w };
            }
        }
    }
    return res;
}

inline figure figure_of(const skeleton & s) {
    const auto & at = s.at;
    const int n = (int) at.size();
    float low = std::numeric_limits<float>::infinity(), high = -low;
    for (const auto & c : s.corners) { low = std::min(low, c[1]); high = std::max(high, c[1]); }
    const float tall = high - low;
    std::vector<std::vector<int>> kids(n);
    for (int j = 0; j < n; j++) { if (s.parents[j] >= 0) { kids[s.parents[j]].push_back(j); } }
    const auto flat = [](vec v) { v[1] = 0; return v; };
    // the way from a joint to the end behind it that is the most of something
    const auto way = [&](int from, auto && much) {
        int best = from;
        for (int j = from; j < n; j++) {
            int up = j;
            while (up > from) { up = s.parents[up]; }
            if (up == from && kids[j].empty() && (!kids[best].empty() || much(at[j]) > much(at[best]))) { best = j; }
        }
        std::vector<int> path;
        for (int j = best; j != from; j = s.parents[j]) { path.push_back(j); }
        path.push_back(from);
        std::reverse(path.begin(), path.end());
        return path;
    };
    figure res = {};
    for (int hips = 0; hips < n; hips++) {
        std::vector<limb> legs;
        std::vector<int>  tops;
        for (int k : kids[hips]) {
            const auto path = way(k, [](const vec & v) { return -v[1]; });
            size_t a = 0;
            while (a + 1 < path.size() && length(flat(at[path[a]] - at[hips])) < 0.015f * tall) { a++; } // a branch often begins where the joint before it is
            const float top = at[path[a]][1] - low;
            if (top < 0.25f * tall || at[path.back()][1] - low > 0.15f * tall || a + 2 >= path.size()) { continue; }
            size_t knee = a + 1, foot;
            for (size_t i = knee; i + 1 < path.size(); i++) { if (std::fabs(at[path[i]][1] - low - 0.5f * top) < std::fabs(at[path[knee]][1] - low - 0.5f * top)) { knee = i; } }
            for (foot = knee + 1; foot + 1 < path.size(); foot++) { const vec next = at[path[foot + 1]] - at[path[foot]]; if (length(flat(next)) > 0.6f * length(next)) { break; } } // from the ankle on it goes to the front
            if (foot >= path.size() || at[path[knee]][1] - low > 0.8f * top || at[path[knee]][1] - low < 0.2f * top) { continue; }
            legs.push_back({ path[a], path[knee], path[foot] });
            tops.push_back(k);
        }
        if (legs.size() != 2) { continue; }
        const vec apart = flat(at[legs[1].upper] - at[legs[0].upper]);
        if (length(apart) < 0.03f * tall) { continue; }
        res.hips  = hips;
        res.floor = low;
        res.ahead = cross(unit(apart), { 0, 1, 0 });
        if (res.ahead[2] < 0) { res.ahead = res.ahead * -1.0f; }
        // the feet are longer in front of the ankles than behind them
        float front = 0;
        size_t n_low = 0;
        for (const auto & c : s.corners) { if (c[1] < low + 0.03f * tall) { front += dot(c, res.ahead); n_low++; } }
        if (front / n_low - dot((at[legs[0].end] + at[legs[1].end]) * 0.5f, res.ahead) < -0.02f * tall) { res.ahead = res.ahead * -1.0f; }
        const vec left = cross({ 0, 1, 0 }, res.ahead);
        if (dot(apart, left) > 0) { std::swap(legs[0], legs[1]); }
        res.legs = { legs[0], legs[1] };
        int trunk = -1;
        for (int k : kids[hips]) { if (k != tops[0] && k != tops[1] && at[way(k, [](const vec & v) { return v[1]; }).back()][1] > at[hips][1] + 0.1f * tall) { trunk = k; } }
        res.shoulders = high;
        if (trunk < 0) { return res; }
        res.spine = way(trunk, [&](const vec & v) { return v[1] - 2 * length(flat(v - at[hips])); }); // the head, not a hand that is held up
        int n_arms = 0;
        for (int i = 0; i < 2; i++) {
            const vec out = left * (i == 0 ? 1.0f : -1.0f);
            const auto path = way(trunk, [&](const vec & v) { return dot(v, out); });
            size_t a = 0;
            while (a < path.size() && (dot(at[path[a]] - at[hips], out) < 0.04f * tall || std::find(res.spine.begin(), res.spine.end(), path[a]) != res.spine.end())) { a++; }
            if (a + 1 >= path.size()) { continue; }
            if (a + 2 < path.size() && length(at[path[a + 2]] - at[path[a + 1]]) > 1.3f * length(at[path[a + 1]] - at[path[a]])) { a++; } // the collar bone
            res.arms[i] = { path[a], path[a + 1], a + 2 < path.size() ? path[a + 2] : -1 };
            n_arms++;
        }
        res.has_arms = n_arms == 2;
        if (res.has_arms) { res.shoulders = (at[res.arms[0].upper][1] + at[res.arms[1].upper][1]) / 2; }
        return res;
    }
    throw std::runtime_error("a motion of a person needs a figure that stands on two legs, all of it in the picture; this object's bones show none");
}

// the first motion of a file, at the times that it was written for
inline moves moves_of(const glb_file & f, const skeleton & s, int hips) {
    const auto & about = f.about;
    if (!about.contains("animations") || about["animations"].empty()) { throw std::runtime_error("the file holds no motion"); }
    const auto & all = about["animations"][0];
    std::map<size_t, glb_file::values> turns, places;
    size_t i_times = SIZE_MAX;
    for (const auto & c : all.at("channels")) {
        const auto & to = all.at("samplers").at(c.at("sampler").get<size_t>());
        const std::string path = c.at("target").at("path");
        if (i_times == SIZE_MAX) { i_times = to.at("input"); }
        if ((path != "rotation" && path != "translation") || to.at("input") != i_times || to.value("interpolation", "LINEAR") != "LINEAR") { throw std::runtime_error("the file keeps its motion in a way that is not supported"); }
        (path == "rotation" ? turns : places)[c.at("target").at("node").get<size_t>()] = f.values_of(to.at("output"), path == "rotation" ? "VEC4" : "VEC3");
    }
    const auto times = f.values_of(i_times, "SCALAR");
    moves res;
    if (const auto & asset = about.at("asset"); asset.contains("extras") && asset["extras"].contains("first")) {
        const auto seen = asset["extras"]["first"].get<std::vector<float>>();
        if (seen.size() == s.at.size() * 3) { for (size_t j = 0; j < s.at.size(); j++) { res.first.push_back({ seen[j * 3], -seen[j * 3 + 1], seen[j * 3 + 2] }); } }
    }
    for (size_t k = 0; k < times.n; k++) {
        float t;
        std::memcpy(&t, times.at + k * times.step, sizeof(t));
        res.times.push_back(t);
        std::vector<mat> world;
        std::vector<vec> at;
        for (size_t j = 0; j < s.at.size(); j++) {
            const auto & node = about.at("nodes").at(s.nodes[j]);
            auto q = node.value("rotation", std::array<float, 4>{ 0, 0, 0, 1 });
            auto p = node.value("translation", vec{ 0, 0, 0 });
            const auto it = turns.find(s.nodes[j]), moved = places.find(s.nodes[j]);
            if (it != turns.end() && k < it->second.n) { std::memcpy(q.data(), it->second.at + k * it->second.step, sizeof(q)); }
            if (moved != places.end() && k < moved->second.n) { std::memcpy(p.data(), moved->second.at + k * moved->second.step, sizeof(p)); }
            const int up = s.parents[j];
            const mat own = body_motion::turn_of(q[0], q[1], q[2], q[3]);
            world.push_back(up < 0 ? own : world[up] * own);
            at.push_back(up < 0 ? p : at[up] + world[up] * p);
        }
        res.hips.push_back(at[hips]);
        for (size_t j = 0; j < s.at.size(); j++) { world[j] = world[j] * turned_back(s.turns[j]); } // against how it stands when nothing moves
        res.turns.push_back(std::move(world));
    }
    return res;
}

// does the clip begin with this very object as it stands? Seen from the front, each part of its arms and legs points as its own does. The picture tells it where the clip left its points; the body that was read
// from it is a guess for what the picture does not show: a robot with short legs has no knee that is found, and its legs are read as bent, in each clip another way. There hip and foot tell it alone.
// Less than 45 degrees off counts as the same. How far to the front a limb points is left out: that is what is read wrong
inline bool begins_as(const skeleton & from, const moves & m, const skeleton & to) {
    const figure a = figure_of(from), b = figure_of(to);
    const mat face = turn_about({ 0, 1, 0 }, std::atan2(cross(b.ahead, a.ahead)[1], dot(b.ahead, a.ahead)));
    constexpr float sure = 0.7f; // of a point: a person's have 0.94 and more, the knees of a toy robot 0.5, its arms 0.8
    const auto same = [&](int a0, int a1, int b0, int b1) {
        vec is = m.first.empty() ? m.turns[0][a0] * (from.at[a1] - from.at[a0]) : m.first[a1] - m.first[a0], own = face * (to.at[b1] - to.at[b0]);
        is[2] = own[2] = 0; // both look along z
        return a1 < 0 || b1 < 0 || dot(unit(is), unit(own)) > std::sqrt(0.5f);
    };
    const auto limbs = [&](const limb & x, const limb & y) {
        if (!m.first.empty() && x.end >= 0 && y.end >= 0 && m.first[x.lower][2] < sure) { return same(x.upper, x.end, y.upper, y.end); }
        return same(x.upper, x.lower, y.upper, y.lower) && same(x.lower, x.end, y.lower, y.end);
    };
    bool res = std::fabs(a.ahead[2]) > 0.9f && limbs(a.legs[0], b.legs[0]) && limbs(a.legs[1], b.legs[1]);
    if (a.has_arms && b.has_arms) { res = res && limbs(a.arms[0], b.arms[0]) && limbs(a.arms[1], b.arms[1]); }
    return res;
}

// from: whose motion it is. Each limb of `to` points where that of `from` does, the hips go as far as its legs are long
// since_first: the clip began with this very object as it stands, so only what changed since then counts. A body that is not built as a person, with short legs, is read as one that crouches: that goes away
inline moves carried(const skeleton & from, const moves & m, const skeleton & to, bool since_first = false) {
    const figure a = figure_of(from), b = figure_of(to);
    const mat face = turn_about({ 0, 1, 0 }, std::atan2(dot(cross(a.ahead, b.ahead), { 0, 1, 0 }), dot(a.ahead, b.ahead)));
    struct link { int from; mat first; };
    std::map<int, link> links;
    const auto as = [&](int a0, int a1, int b0, int b1) { // turns this limb so that it points as the other one does when nothing moves
        const vec has = unit(to.at[b1] - to.at[b0]), wants = unit(face * (from.at[a1] - from.at[a0])), axis = cross(has, wants);
        return length(axis) < 1e-5f ? (dot(has, wants) > 0 ? body_motion::same : turn_about(b.ahead, 3.14159265f)) : turn_about(unit(axis), std::atan2(length(axis), dot(has, wants)));
    };
    for (int j = b.hips; j >= 0; j = to.parents[j]) { links[j] = { a.hips, body_motion::same }; }
    // the spine by height: 0 the hips, 1 the shoulders, 2 the top
    const auto height = [](const skeleton & s, const figure & f, int j) {
        const float h = s.at[f.hips][1], y = s.at[j][1], top = std::max(s.at[f.spine.back()][1], f.shoulders + 1e-6f);
        return y <= f.shoulders ? (y - h) / std::max(f.shoulders - h, 1e-6f) : 1 + (y - f.shoulders) / (top - f.shoulders);
    };
    if (!a.spine.empty()) {
        for (int j : b.spine) {
            int best = a.spine[0];
            for (int i : a.spine) { if (std::fabs(height(from, a, i) - height(to, b, j)) < std::fabs(height(from, a, best) - height(to, b, j))) { best = i; } }
            links[j] = { best, body_motion::same };
        }
    }
    for (int i = 0; i < 2; i++) {
        const auto & l = a.legs[i], & k = b.legs[i];
        links[k.upper] = { l.upper, as(l.upper, l.lower, k.upper, k.lower) };
        links[k.lower] = { l.lower, as(l.lower, l.end, k.lower, k.end) };
        links[k.end]   = { l.end, body_motion::same };
        if (!a.has_arms || !b.has_arms) { continue; }
        const auto & r = a.arms[i], & q = b.arms[i];
        const mat upper = as(r.upper, r.lower, q.upper, q.lower), lower = r.end < 0 || q.end < 0 ? upper : as(r.lower, r.end, q.lower, q.end);
        links[q.upper] = { r.upper, upper };
        links[q.lower] = { r.lower, lower };
        if (q.end >= 0) { links[q.end] = { r.end < 0 ? r.lower : r.end, lower }; }
    }
    const float larger = (to.at[b.hips][1] - b.floor) / std::max(from.at[a.hips][1] - a.floor, 1e-6f);
    moves res;
    res.times = m.times;
    float least = std::numeric_limits<float>::infinity();
    const size_t n_apart = to.corners.size() / 5000 + 1; // enough to find where it touches the floor
    for (size_t f = 0; f < m.times.size(); f++) {
        vec way = m.hips[f] - (since_first ? m.hips[0] : from.at[a.hips]);
        if (!since_first) {
            way[0] -= m.hips[0][0] - from.at[a.hips][0];
            way[2] -= m.hips[0][2] - from.at[a.hips][2];
        }
        res.hips.push_back(to.at[b.hips] + (face * way) * larger);
        std::vector<mat> world;
        for (size_t j = 0; j < to.at.size(); j++) {
            const auto it = links.find((int) j);
            world.push_back(it != links.end() ? face * m.turns[f][it->second.from] * turned_back(since_first ? face * m.turns[0][it->second.from] : face) * (since_first ? body_motion::same : it->second.first) : to.parents[j] < 0 ? body_motion::same : world[to.parents[j]]);
        }
        res.turns.push_back(std::move(world));
    }
    const auto lowest = [&](const vec & hips, const std::vector<mat> & world) {
        std::vector<vec> at(to.at.size());
        for (size_t j = 0; j < at.size(); j++) { at[j] = to.parents[j] < 0 ? hips + world[j] * (to.at[j] - to.at[b.hips]) : at[to.parents[j]] + world[to.parents[j]] * (to.at[j] - to.at[to.parents[j]]); }
        float y_least = std::numeric_limits<float>::infinity();
        for (size_t v = 0; v < to.corners.size(); v += n_apart) {
            float y = 0;
            for (const auto & [j, w] : to.holds[v]) { if (w > 0) { y += w * (at[j] + world[j] * (to.corners[v] - to.at[j]))[1]; } }
            y_least = std::min(y_least, y);
        }
        return y_least;
    };
    if (since_first) { // how far the whole body leans to the front is a guess from one picture. Who stands has a sole flat on the floor: the body turns until the flatter foot is, over a quarter of a second as that may change
        std::vector<vec> up;
        for (const auto & world : res.turns) {
            const vec l = world[b.legs[0].end] * vec { 0, 1, 0 }, k = world[b.legs[1].end] * vec { 0, 1, 0 };
            up.push_back(l[1] > k[1] ? l : k);
        }
        for (size_t f = 0; f < up.size(); f++) {
            vec mean = { 0, 0, 0 };
            for (size_t o = 0; o < up.size(); o++) { const float off = (res.times[o] - res.times[f]) / 0.12f; if (std::fabs(off) < 3) { mean = mean + up[o] * std::exp(-off * off / 2); } }
            mean = unit(mean);
            const vec axis = cross(mean, { 0, 1, 0 });
            if (length(axis) < 1e-5f) { continue; }
            const mat back = turn_about(unit(axis), std::atan2(length(axis), mean[1]));
            const float was = lowest(res.hips[f], res.turns[f]);
            for (auto & w : res.turns[f]) { w = back * w; }
            res.hips[f][1] += was - lowest(res.hips[f], res.turns[f]); // as high over the floor as it was read
        }
    }
    for (size_t f = 0; f < res.turns.size(); f++) { least = std::min(least, lowest(res.hips[f], res.turns[f])); }
    for (auto & h : res.hips) { h[1] += b.floor - least; } // the lowest corner of all frames stands on the floor
    return res;
}

// "1walk 3stop 1turn the head left 45deg": what happens one after the other, the number in front of each is its seconds. Without such a number in front it is one motion, 0: as long as the model likes
struct part { float seconds; std::string text; };
inline std::vector<part> parts_of(const std::string & text) {
    std::vector<part> res;
    std::istringstream in(text);
    for (std::string w; in >> w;) {
        size_t n = 0;
        while (n < w.size() && (std::isdigit((unsigned char) w[n]) || (n > 0 && w[n] == '.'))) { n++; }
        const std::string said = w.substr(n);
        const bool measure = said == "deg" || said == "degrees" || said == "x" || said == "m" || said == "cm" || said == "s" || said == "times" || said == "st" || said == "nd" || said == "rd" || said == "th";
        const float seconds = n > 0 && n < 8 && !measure && !said.empty() && std::isalpha((unsigned char) said[0]) ? std::strtof(w.substr(0, n).c_str(), nullptr) : 0.0f;
        if (seconds > 0) { res.push_back({ seconds, said }); }
        else if (res.empty()) { return { { 0, text } }; }
        else { res.back().text += " " + w; }
    }
    for (auto & p : res) { while (p.text.size() > 1 && (p.text.back() == ',' || p.text.back() == ';')) { p.text.pop_back(); } }
    return res.empty() ? std::vector<part> { { 0, text } } : res;
}

// one motion after the other: each goes on where the one before it ended, looks the same way and comes out of its pose. seconds: of each, 0 all of it
inline moves joined(const std::vector<moves> & all, const std::vector<float> & seconds, int hips, const vec & ahead) {
    constexpr int n_over = 10; // frames from the last pose into the motion
    moves res;
    for (size_t k = 0; k < all.size(); k++) {
        const auto & m = all[k];
        const size_t n = seconds[k] > 0 ? std::min(m.times.size(), (size_t) std::max(1L, std::lround(seconds[k] * body_motion::fps))) : m.times.size();
        mat face = body_motion::same;
        vec first = m.hips[0], start = first;
        const auto before = res.turns.empty() ? std::vector<mat>() : res.turns.back();
        if (k > 0) {
            vec was = before[hips] * ahead, is = m.turns[0][hips] * ahead;
            was[1] = is[1] = 0;
            if (length(was) > 0.1f && length(is) > 0.1f) { face = turn_about({ 0, 1, 0 }, std::atan2(cross(is, was)[1], dot(is, was))); } // lying down it looks nowhere
            start = res.hips.back();
        }
        for (size_t f = 0; f < n; f++) {
            vec at = face * (m.hips[f] - first);
            at = { start[0] + at[0], m.hips[f][1], start[2] + at[2] };
            auto turns = m.turns[f];
            for (auto & t : turns) { t = face * t; }
            if (k > 0 && f < n_over) {
                const float u = (f + 1.0f) / (n_over + 1), w = u * u * (3 - 2 * u);
                at[1] = start[1] + (at[1] - start[1]) * w;
                for (size_t j = 0; j < turns.size(); j++) {
                    auto a = body_motion::quaternion(before[j]), b = body_motion::quaternion(turns[j]);
                    const float side = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0 ? -1.0f : 1.0f;
                    for (int c = 0; c < 4; c++) { b[c] = a[c] * (1 - w) + b[c] * side * w; }
                    turns[j] = body_motion::turn_of(b[0], b[1], b[2], b[3]);
                }
            }
            res.times.push_back(res.times.size() / body_motion::fps);
            res.hips.push_back(at);
            res.turns.push_back(std::move(turns));
        }
    }
    return res;
}

// the object with this motion in front of those it has, in place of one of the same name. hips: the joint that m.hips belongs to
inline bool write_moves(const glb_file & target, const skeleton & to, const moves & m, int hips, const std::string & out, const std::string & name = "motion") {
    const size_t n = m.times.size();
    return target.write_changed(out, [&](nlohmann::json & about, const glb_file::adder & add) {
        using json = nlohmann::json;
        json samplers = json::array(), channels = json::array();
        const size_t i_times = add(m.times.data(), n * sizeof(float), 5126, "SCALAR", n);
        about["accessors"][i_times]["min"] = { m.times.front() };
        about["accessors"][i_times]["max"] = { m.times.back() };
        const auto move = [&](size_t node, const char * what, size_t i) {
            channels.push_back({ { "sampler", samplers.size() }, { "target", { { "node", node }, { "path", what } } } });
            samplers.push_back({ { "input", i_times }, { "output", i }, { "interpolation", "LINEAR" } });
        };
        std::vector<int> up(about["nodes"].size(), -1);
        for (size_t i = 0; i < up.size(); i++) { for (const auto & c : about["nodes"][i].value("children", json::array())) { up.at(c.get<size_t>()) = (int) i; } }
        for (size_t j = 0; j < to.at.size(); j++) {
            const int holder = to.parents[j];
            mat above = body_motion::same; // what holds the first joint: how it is turned, how large it makes it and where it stands
            float size = 1;
            vec stands = { 0, 0, 0 };
            if (holder < 0) {
                for (int i = up[to.nodes[j]]; i >= 0; i = up[i]) {
                    const auto & node = about["nodes"][i];
                    if (node.contains("matrix")) { throw std::runtime_error("the .glb file keeps its bones in a way that is not supported"); }
                    const auto q = node.value("rotation", std::array<float, 4>{ 0, 0, 0, 1 });
                    const mat own = body_motion::turn_of(q[0], q[1], q[2], q[3]);
                    const float s = node.value("scale", vec{ 1, 1, 1 })[0];
                    stands = own * stands * s + node.value("translation", vec{ 0, 0, 0 });
                    above = own * above;
                    size *= s;
                }
            }
            std::vector<std::array<float, 4>> turns(n);
            std::vector<vec> places(n);
            for (size_t f = 0; f < n; f++) {
                const mat before = holder < 0 ? above : m.turns[f][holder] * to.turns[holder];
                turns[f] = body_motion::quaternion(turned_back(before) * m.turns[f][j] * to.turns[j]);
                if (f > 0) { // the short way
                    float d = 0;
                    for (int c = 0; c < 4; c++) { d += turns[f][c] * turns[f - 1][c]; }
                    if (d < 0) { for (float & x : turns[f]) { x = -x; } }
                }
                places[f] = turned_back(above) * (m.hips[f] + m.turns[f][j] * (to.at[j] - to.at[hips]) - stands) * (1 / size);
            }
            about["nodes"][to.nodes[j]].erase("matrix");
            move(to.nodes[j], "rotation", add(turns.data(), n * sizeof(turns[0]), 5126, "VEC4", n));
            if (holder < 0) { move(to.nodes[j], "translation", add(places.data(), n * sizeof(places[0]), 5126, "VEC3", n)); }
        }
        json all = json::array({ { { "name", name }, { "samplers", samplers }, { "channels", channels } } }); // the first is what a viewer plays
        for (const auto & had : about.value("animations", json::array())) { if (had.value("name", "") != name) { all.push_back(had); } }
        about["animations"] = all;
    });
}

// figure: a .glb with bones, motions: some with bones that move, all of one skeleton, and how long each goes on. out: the figure with these one after the other as its motion NAME
inline bool write(const std::vector<std::string> & motions, const std::vector<float> & seconds, const std::string & figure_file, const std::string & out, bool clip = false, const std::string & name = "motion") {
    const glb_file target(figure_file);
    const auto from = skeleton_of(glb_file(motions.at(0))), to = skeleton_of(target);
    const auto who = figure_of(from);
    std::vector<moves> all;
    for (const auto & motion : motions) { all.push_back(moves_of(glb_file(motion), from, who.hips)); }
    const auto whole = joined(all, seconds, who.hips, who.ahead);
    return write_moves(target, to, carried(from, whole, to, clip && begins_as(from, whole, to)), figure_of(to).hips, out, name);
}

// another name for the one motion of a .glb
inline bool name_motion(const std::string & path, const std::string & name) {
    return glb_file(path).write_changed(path, [&](nlohmann::json & about, const glb_file::adder &) { about.at("animations").at(0)["name"] = name; });
}

} // namespace mesh_move
