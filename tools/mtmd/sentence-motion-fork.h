#pragma once

// HY-Motion: what stands behind its network. From the numbers of each frame to a wooden figure that moves, written as .glb.
// Ported from HY-Motion 1.0 (Tencent, its own community licence).

#include "body-motion-fork.h"

#include <iterator>

namespace sentence_motion {

using body_motion::mat;
using body_motion::vec;
using body_motion::numbers;
using body_motion::operator+;
using body_motion::operator-;
using body_motion::operator*;

constexpr int n_joints = 52, n_moving = 22; // the fingers stay as they are
constexpr int n_values = 201;               // of a frame: where the figure is, its joints as two columns of a turn each, and where they are, which is not used
constexpr int n_least = 20, n_most = 360;   // frames
constexpr int n_near = 60;                  // frames before and behind that a frame sees
constexpr int n_text_most = 128;            // rows of the sentence
constexpr float fps = body_motion::fps;

struct figure { // in the pose in which nothing is turned, in meters
    std::vector<vec> corners;
    std::vector<std::array<uint32_t, 3>> faces;
    std::vector<std::array<std::pair<float, int>, 4>> holds;
    std::array<vec, n_joints> at, ways;
    std::array<mat, n_joints> turns, usual;
    std::array<int, n_joints> parents;
};
struct moves {
    std::vector<std::array<mat, n_joints>> turns; // against the joint that holds it
    std::vector<vec> at;
};

// two columns of a turn, one behind the other in each row
inline mat turn_of_columns(const float * v) {
    const float rows[6] = { v[0], v[2], v[4], v[1], v[3], v[5] };
    return body_motion::turned_back(body_motion::turn_of_six(rows));
}

inline figure figure_of(const numbers & t) {
    const auto table = [&](const char * name, size_t n) -> const std::vector<float> & { // n: of each row
        const auto it = t.find(name);
        if (it == t.end() || it->second.empty() || it->second.size() % n != 0) { throw std::runtime_error(std::string("the wooden figure has no table ") + name + " as it has to be"); }
        return it->second;
    };
    const auto & corners = table("v_template", 3), & joints = table("j_template", n_joints * 3), & parents = table("kintree", n_joints), & faces = table("faces", 3), & of = table("skinIndice", 4), & weights = table("skinWeights", 4);
    figure res;
    for (size_t v = 0; v < corners.size() / 3; v++) {
        res.corners.push_back(body_motion::vec_at(corners, v));
        std::array<std::pair<float, int>, 4> four;
        for (int i = 0; i < 4; i++) {
            four[i] = { weights.at(v * 4 + i), (int) of.at(v * 4 + i) };
            if (four[i].second < 0 || four[i].second >= n_joints) { throw std::runtime_error("the wooden figure has a corner that no joint holds"); }
        }
        res.holds.push_back(four);
    }
    for (size_t f = 0; f < faces.size() / 3; f++) {
        res.faces.push_back({ (uint32_t) faces[f * 3], (uint32_t) faces[f * 3 + 1], (uint32_t) faces[f * 3 + 2] });
        for (uint32_t v : res.faces.back()) { if (v >= res.corners.size()) { throw std::runtime_error("the wooden figure has a face without its corners"); } }
    }
    for (int j = 0; j < n_joints; j++) {
        const int p = (int) parents[j];
        if (p >= j || (p < 0) != (j == 0)) { throw std::runtime_error("the joints of the wooden figure are in no order"); }
        res.parents[j] = p;
        res.at[j]      = body_motion::vec_at(joints, j);
        res.ways[j]    = p < 0 ? res.at[j] : res.at[j] - res.at[p];
        res.turns[j]   = res.usual[j] = body_motion::same;
    }
    return res;
}

// each value becomes that of the best curve of the fifth degree through the 11 values around it, at the ends through the first and last 11
inline std::vector<vec> along_curves(const std::vector<vec> & v) {
    constexpr int n = 11, degree = 5;
    if ((int) v.size() < n) { return v; }
    double base[degree + 1][n]; // polynomials that stand across each other
    for (int d = 0; d <= degree; d++) {
        for (int i = 0; i < n; i++) { base[d][i] = std::pow((i - n / 2) / double(n / 2), d); }
        for (int e = 0; e < d; e++) {
            double s = 0;
            for (int i = 0; i < n; i++) { s += base[d][i] * base[e][i]; }
            for (int i = 0; i < n; i++) { base[d][i] -= s * base[e][i]; }
        }
        double s = 0;
        for (double x : base[d]) { s += x * x; }
        for (double & x : base[d]) { x /= std::sqrt(s); }
    }
    std::vector<vec> res(v.size());
    for (int f = 0; f < (int) v.size(); f++) {
        const int from = std::clamp(f - n / 2, 0, (int) v.size() - n);
        for (int c = 0; c < 3; c++) {
            double all = 0;
            for (const auto & p : base) {
                double s = 0;
                for (int i = 0; i < n; i++) { s += p[i] * v[from + i][c]; }
                all += s * p[f - from];
            }
            res[f][c] = (float) all;
        }
    }
    return res;
}

// the middle of the turns of 4 frames before and behind, the near ones count more (Markley: the largest eigenvector of the sum of q * q)
inline std::vector<mat> even_turns(const std::vector<mat> & turns) {
    constexpr int reach = 4;
    std::vector<std::array<float, 4>> q;
    for (const auto & t : turns) { q.push_back(body_motion::quaternion(t)); }
    std::vector<mat> res;
    for (int f = 0; f < (int) q.size(); f++) {
        double m[4][4] = {};
        for (int i = -reach; i <= reach; i++) {
            const auto & a = q[std::clamp(f + i, 0, (int) q.size() - 1)];
            for (int r = 0; r < 4; r++) { for (int c = 0; c < 4; c++) { m[r][c] += std::exp(-0.5 * i * i) * a[r] * a[c]; } }
        }
        std::array<double, 4> x = { q[f][0], q[f][1], q[f][2], q[f][3] };
        for (int round = 0; round < 200; round++) {
            std::array<double, 4> y = {};
            double s = 0, moved = 0;
            for (int r = 0; r < 4; r++) { for (int c = 0; c < 4; c++) { y[r] += m[r][c] * x[c]; } s += y[r] * y[r]; }
            for (int r = 0; r < 4; r++) { y[r] /= std::sqrt(s); moved += std::abs(y[r] - x[r]); }
            x = y;
            if (moved < 1e-9) { break; }
        }
        res.push_back(body_motion::turn_of((float) x[0], (float) x[1], (float) x[2], (float) x[3]));
    }
    return res;
}

// out: [n_values, frames], as the network gives them
inline moves moves_of(const std::vector<float> & out, const std::vector<float> & mean, const std::vector<float> & spread, const figure & b) {
    if (mean.size() != n_values || spread.size() != n_values || out.empty() || out.size() % n_values != 0) { throw std::runtime_error("the motion has another size than its model file says"); }
    const size_t n = out.size() / n_values;
    const auto value = [&](size_t f, int i) { return out[f * n_values + i] * (spread[i] < 1e-3f ? 0.0f : spread[i]) + mean[i]; };
    moves res;
    res.turns.resize(n);
    for (size_t f = 0; f < n; f++) { res.at.push_back({ value(f, 0), value(f, 1), value(f, 2) }); res.turns[f].fill(body_motion::same); }
    res.at = along_curves(res.at);
    for (int j = 0; j < n_moving; j++) {
        std::vector<mat> turns;
        for (size_t f = 0; f < n; f++) {
            float v[6];
            for (int i = 0; i < 6; i++) { v[i] = value(f, 3 + j * 6 + i); }
            turns.push_back(turn_of_columns(v));
        }
        turns = even_turns(turns);
        for (size_t f = 0; f < n; f++) { res.turns[f][j] = turns[f]; }
    }
    // its lowest corner in all frames stands on the ground
    float ground = std::numeric_limits<float>::infinity();
    for (size_t f = 0; f < n; f++) {
        std::array<mat, n_joints> world;
        std::array<vec, n_joints> at;
        for (int j = 0; j < n_joints; j++) {
            const int p = b.parents[j];
            world[j] = p < 0 ? res.turns[f][j] : world[p] * res.turns[f][j];
            at[j]    = p < 0 ? b.ways[j] + res.at[f] : at[p] + world[p] * b.ways[j];
        }
        for (size_t v = 0; v < b.corners.size(); v++) {
            float y = 0;
            for (const auto & [w, j] : b.holds[v]) {
                if (w <= 0) { continue; }
                const vec d = b.corners[v] - b.at[j];
                y += w * (world[j][3] * d[0] + world[j][4] * d[1] + world[j][5] * d[2] + at[j][1]);
            }
            ground = std::min(ground, y);
        }
    }
    for (auto & at : res.at) { at = at + b.at[0]; at[1] -= ground; } // of the hips, as the .glb wants it
    return res;
}

// as its publisher names them: 22 of the body, then 15 of each hand
inline std::vector<std::string> names() {
    std::vector<std::string> res = { "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2", "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot", "Neck", "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist" };
    for (const char * side : { "L_", "R_" }) {
        for (const char * finger : { "Index", "Middle", "Pinky", "Ring", "Thumb" }) { for (int i = 1; i <= 3; i++) { res.push_back(side + (finger + std::to_string(i))); } }
    }
    return res;
}

// Who sees whom: a frame the frames near it and the sentence, the sentence itself alone. 1 = not seen; [n + n_text, n + n_text], by rows that look
inline std::vector<uint8_t> hidden_of(int n, int n_text) {
    const int all = n + n_text;
    std::vector<uint8_t> res((size_t) all * all, 0);
    for (int q = 0; q < all; q++) { for (int k = 0; k < n; k++) { res[(size_t) q * all + k] = q >= n || std::abs(q - k) > n_near; } }
    return res;
}

} // namespace sentence_motion
