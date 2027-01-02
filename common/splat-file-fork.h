#pragma once

// Files of Gaussians: .ply as the trainers write it, 32 bits a number, and .spz with 8 to 24 bits a number and gzip around it.

#include "gzip-fork.h"

#include <array>
#include <cmath>
#include <map>
#include <sstream>
#include <stdexcept>

// all as in a .ply: the logarithm of the sizes, the opacity before its sigmoid, w of the turn first
struct splats_fork {
    size_t n = 0;
    int n_sh = 0;               // values of a colour besides its middle: 0, 3, 8 or 15
    std::vector<float> places;  // [n][3]
    std::vector<float> opacity; // [n]
    std::vector<float> colours; // [n][3]
    std::vector<float> sizes;   // [n][3]
    std::vector<float> turns;   // [n][4]
    std::vector<float> sh;      // [n][n_sh][3]
};

// the 15 values that sh is multiplied with, for the direction one looks along, of length 1
inline std::array<double, 15> splat_waves(double x, double y, double z) {
    static constexpr double a = 0.4886025119029199, b = 1.0925484305920792, c = 0.31539156525252005, d = 0.5462742152960396, e = 0.5900435899266435, f = 2.890611442640554, g = 0.4570457994644658, h = 0.3731763325901154, k = 1.445305721320277;
    return { -a * y, a * z, -a * x,
        b * x * y, -b * y * z, c * (2 * z * z - x * x - y * y), -b * x * z, d * (x * x - y * y),
        -e * y * (3 * x * x - y * y), f * x * y * z, -g * y * (4 * z * z - x * x - y * y), h * z * (2 * z * z - 3 * x * x - 3 * y * y), -g * x * (4 * z * z - x * x - y * y), k * z * (x * x - y * y), -e * x * (x * x - 3 * y * y) };
}

// a model that has z above and x in front, to y above and z in front: x, y, z become y, z, x
inline void splats_upright(splats_fork & s) {
    for (size_t i = 0; i < s.n; i++) {
        float * p = &s.places[3 * i], * t = &s.turns[4 * i];
        const float x = p[0], qw = t[0], qx = t[1], qy = t[2], qz = t[3];
        p[0] = p[1]; p[1] = p[2]; p[2] = x;
        t[0] = 0.5f * (qw + qx + qy + qz);
        t[1] = 0.5f * (qx - qw - qz + qy);
        t[2] = 0.5f * (qy - qw + qz - qx);
        t[3] = 0.5f * (qz - qw - qy + qx);
    }
    // what a degree gives in some directions says what its values must be after the turn: as many equations as values
    for (int degree = 1, first = 0; first < s.n_sh; first += 2 * degree + 1, degree++) {
        const int m = 2 * degree + 1;
        std::vector<std::vector<double>> rows(m, std::vector<double>(2 * m)); // after | before, solved to 1 | the change
        for (int i = 0; i < m; i++) {
            const double z = 1.0 - (2.0 * i + 1.0) / m * 0.95, angle = 2.399963 * i + 0.3, w = std::sqrt(1.0 - z * z), x = w * std::cos(angle), y = w * std::sin(angle);
            const auto before = splat_waves(x, y, z), after = splat_waves(y, z, x);
            for (int j = 0; j < m; j++) { rows[i][j] = after[first + j]; rows[i][m + j] = before[first + j]; }
        }
        for (int c = 0; c < m; c++) {
            int best = c;
            for (int i = c + 1; i < m; i++) { if (std::fabs(rows[i][c]) > std::fabs(rows[best][c])) { best = i; } }
            std::swap(rows[c], rows[best]);
            const double by = rows[c][c];
            for (double & v : rows[c]) { v /= by; }
            for (int i = 0; i < m; i++) {
                const double k = rows[i][c];
                for (int j = 0; i != c && j < 2 * m; j++) { rows[i][j] -= k * rows[c][j]; }
            }
        }
        for (size_t i = 0; i < s.n; i++) {
            for (int colour = 0; colour < 3; colour++) {
                float * v = &s.sh[(i * s.n_sh + first) * 3 + colour];
                float made[7] = {};
                for (int j = 0; j < m; j++) { for (int k = 0; k < m; k++) { made[j] += (float) rows[j][m + k] * v[3 * k]; } }
                for (int j = 0; j < m; j++) { v[3 * j] = made[j]; }
            }
        }
    }
}

inline splats_fork splats_of_ply(const std::string & file) {
    const std::string stop = "end_header\n";
    const size_t end = file.substr(0, std::min<size_t>(file.size(), 65536)).find(stop);
    if (file.compare(0, 3, "ply") != 0 || end == std::string::npos) { throw std::invalid_argument("this is no .ply file"); }
    std::istringstream head(file.substr(0, end));
    std::map<std::string, size_t> at; // of the numbers with 32 bits
    size_t row = 0, n = 0;
    bool little = false, first = false, any = false;
    for (std::string line; std::getline(head, line);) {
        std::istringstream words(line);
        std::string what, a, b;
        words >> what >> a >> b;
        if (what == "format") { little = a == "binary_little_endian"; }
        if (what == "element") {
            first = !any && a == "vertex";
            any = true;
            if (first) { n = std::strtoull(b.c_str(), nullptr, 10); }
        }
        if (what == "property" && first) {
            static const std::map<std::string, size_t> bytes = { { "float", 4 }, { "float32", 4 }, { "double", 8 }, { "float64", 8 }, { "char", 1 }, { "uchar", 1 }, { "int8", 1 }, { "uint8", 1 },
                { "short", 2 }, { "ushort", 2 }, { "int16", 2 }, { "uint16", 2 }, { "int", 4 }, { "uint", 4 }, { "int32", 4 }, { "uint32", 4 } };
            const auto it = bytes.find(a);
            if (it == bytes.end()) { throw std::invalid_argument("this .ply holds lists, no Gaussians"); }
            if (a == "float" || a == "float32") { at[b] = row; }
            row += it->second;
        }
    }
    for (const char * name : { "x", "y", "z", "opacity", "f_dc_0", "f_dc_1", "f_dc_2", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3" }) {
        if (!at.count(name)) { throw std::invalid_argument("this .ply holds no Gaussians: it has no " + std::string(name)); }
    }
    if (!little) { throw std::invalid_argument("only a .ply in binary_little_endian can be read"); }
    const size_t data = end + stop.size();
    if (n > (file.size() - data) / row) { throw std::invalid_argument("this .ply is cut off"); }

    int n_rest = 0;
    while (at.count("f_rest_" + std::to_string(n_rest))) { n_rest++; }
    splats_fork res;
    res.n = n;
    res.n_sh = n_rest >= 45 ? 15 : n_rest >= 24 ? 8 : n_rest >= 9 ? 3 : 0;
    const auto read = [&](std::vector<float> & to, const std::vector<std::string> & names) {
        to.resize(n * names.size());
        for (size_t c = 0; c < names.size(); c++) {
            const char * from = file.data() + data + at.at(names[c]);
            for (size_t i = 0; i < n; i++) { std::memcpy(&to[i * names.size() + c], from + i * row, 4); }
        }
    };
    read(res.places, { "x", "y", "z" });
    read(res.opacity, { "opacity" });
    read(res.colours, { "f_dc_0", "f_dc_1", "f_dc_2" });
    read(res.sizes, { "scale_0", "scale_1", "scale_2" });
    read(res.turns, { "rot_0", "rot_1", "rot_2", "rot_3" });
    std::vector<std::string> rest;
    for (int k = 0; k < res.n_sh; k++) { for (int c = 0; c < 3; c++) { rest.push_back("f_rest_" + std::to_string(c * (n_rest / 3) + k)); } } // there all values of red come first
    if (res.n_sh) { read(res.sh, rest); }
    return res;
}

// for who writes a page with it: how large it is, and of a place around its middle where the floor lies and how far nothing stands on it
inline std::string splats_told(const splats_fork & s) {
    if (s.n < 100) { return ""; }
    std::array<std::array<float, 2>, 3> box; // without the farthest hundredth on each side, single ones fly far away
    for (int c = 0; c < 3; c++) {
        std::vector<float> v(s.n);
        for (size_t i = 0; i < s.n; i++) { v[i] = std::isfinite(s.places[3 * i + c]) ? s.places[3 * i + c] : 0.0f; }
        for (const int side : { 0, 1 }) { const size_t at = side ? s.n - 1 - s.n / 100 : s.n / 100; std::nth_element(v.begin(), v.begin() + at, v.end()); box[c][side] = v[at]; }
    }
    const float high = box[1][1] - box[1][0];
    std::array<size_t, 8> parts = {};
    std::vector<float> away; // of what stands on the floor, as high as a person reaches
    for (size_t i = 0; i < s.n; i++) {
        const float * p = &s.places[3 * i];
        parts[(p[0] > 0) + 2 * (p[1] > 0) + 4 * (p[2] > 0)]++;
        if (p[1] > box[1][0] + 0.1f * high && p[1] < box[1][0] + 0.6f * high) { away.push_back(std::hypot(p[0], p[2])); }
    }
    char text[240];
    std::snprintf(text, sizeof(text), "x from %.2f to %.2f, y from %.2f to %.2f, z from %.2f to %.2f", box[0][0], box[0][1], box[1][0], box[1][1], box[2][0], box[2][1]);
    std::string res = text;
    if (*std::max_element(parts.begin(), parts.end()) < 1.05 * *std::min_element(parts.begin(), parts.end()) && !away.empty()) { // as thick in every direction: made of a panorama
        std::nth_element(away.begin(), away.begin() + away.size() / 200, away.end());
        std::snprintf(text, sizeof(text), ", a place all around (0, 0, 0), its floor at y = %.2f, free of things up to %.2f from the middle", box[1][0], away[away.size() / 200]);
        res += text;
    }
    return res;
}

// what the header of a .spz says of it, "" when nothing
inline std::string spz_told(const std::string & file) {
    if (file.size() < 12 || file.compare(0, 2, "\x1f\x8b") != 0 || file[3] != 16) { return ""; }
    const size_t end = file.find('\0', 10);
    return end == std::string::npos ? "" : file.substr(10, end - 10);
}

// version 3 of the format, the axes stay as they are. What splats_told() says stands in the comment that a gzip header has room for
inline std::string splats_to_spz(const splats_fork & s) {
    const auto byte = [](float v) { return (char) (uint8_t) (v > 0.0f ? std::min(std::round(v), 255.0f) : 0.0f); }; // a NaN is 0
    float farthest = 0.0f;
    std::vector<float> thin(s.n);
    for (const float v : s.places) { if (std::isfinite(v)) { farthest = std::max(farthest, std::fabs(v)); } }
    for (size_t i = 0; i < s.n; i++) { thin[i] = std::min({ s.sizes[3 * i], s.sizes[3 * i + 1], s.sizes[3 * i + 2] }); if (!std::isfinite(thin[i])) { thin[i] = 0.0f; } }
    if (s.n) { std::nth_element(thin.begin(), thin.begin() + s.n / 2, thin.end()); }
    // steps of the places: an eighth of how thin the middle one of all is, as far as the farthest still fits in 24 bits. suspect: an eighth
    const int fits = 22 - (farthest > 0.0f ? std::max(-1, (int) std::floor(std::log2(farthest))) : 0);
    const int bits = std::max(0, std::min({ fits, 20, (int) std::ceil(3.0f - (s.n ? thin[s.n / 2] : 0.0f) / std::log(2.0f)) }));

    std::string out;
    out.reserve(16 + s.n * (20 + 3 * s.n_sh));
    const auto put = [&](uint32_t v, int n) { for (int b = 0; b < n; b++) { out += (char) (v >> 8 * b); } };
    put(0x5053474e, 4); put(3, 4); put((uint32_t) s.n, 4);
    put(s.n_sh == 15 ? 3 : s.n_sh == 8 ? 2 : s.n_sh == 3 ? 1 : 0, 1); put(bits, 1); put(0, 2);
    for (const float v : s.places)  { put((uint32_t) (int32_t) (std::isfinite(v) ? std::clamp(std::round(std::ldexp(v, bits)), -8388608.0f, 8388607.0f) : 0.0f), 3); }
    for (const float v : s.opacity) { out += byte(255.0f / (1.0f + std::exp(-v))); }
    for (const float v : s.colours) { out += byte((0.15f * v + 0.5f) * 255.0f); }
    for (const float v : s.sizes)   { out += byte((v + 10.0f) * 16.0f); }
    for (size_t i = 0; i < s.n; i++) { // the largest of the four is left out, its place stands in the upper two bits
        const float * t = &s.turns[4 * i];
        const float len = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2] + t[3] * t[3]);
        float q[4] = { t[1], t[2], t[3], t[0] };
        if (!(len > 0.0f) || !std::isfinite(len)) { q[0] = q[1] = q[2] = 0.0f; q[3] = 1.0f; } else { for (float & v : q) { v /= len; } }
        int most = 0;
        for (int k = 1; k < 4; k++) { if (std::fabs(q[k]) > std::fabs(q[most])) { most = k; } }
        uint32_t v = most;
        for (int k = 0; k < 4; k++) {
            if (k != most) { v = v << 10 | (uint32_t) ((q[k] < 0.0f) != (q[most] < 0.0f)) << 9 | std::min(511u, (uint32_t) (511.0f * std::fabs(q[k]) * std::sqrt(2.0f) + 0.5f)); }
        }
        put(v, 4);
    }
    for (size_t i = 0; i < s.sh.size(); i++) {
        const int step = i / 3 % s.n_sh < 3 ? 8 : 16; // the finer ones say less
        const float v = std::isfinite(s.sh[i]) ? std::clamp(s.sh[i], -2.0f, 2.0f) : 0.0f;
        out += (char) (uint8_t) std::clamp(((int) std::round(v * 128.0f) + 128 + step / 2) / step * step, 0, 255);
    }
    std::string file = gzip_fork(out);
    if (const std::string told = splats_told(s); !told.empty()) {
        file[3] = 16;
        file.insert(10, told + '\0');
    }
    return file;
}
