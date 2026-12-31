#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

// What a latent looks like before it is decoded: each cell of it as a weighted sum of its values. The weights are those with the least squared error against what the decoder made of the same
// latent. Enough to see what a picture or an object becomes while its steps still run, and costs nothing beside one of them.

struct latent_look {
    int n_values = 0, n_out = 0;
    std::vector<float> weights; // n_out rows of n_values and a constant

    bool empty() const { return weights.empty(); }

    void apply(const float * cell, float * out) const {
        for (int o = 0; o < n_out; o++) {
            const float * w = &weights[(size_t) o * (n_values + 1)];
            float sum = w[n_values];
            for (int i = 0; i < n_values; i++) { sum += w[i] * cell[i]; }
            out[o] = sum;
        }
    }
};

// cells: n of n_values each, made: n of n_out each. Empty with fewer cells than unknowns
inline latent_look latent_look_of(const std::vector<float> & cells, int n_values, const std::vector<float> & made, int n_out) {
    const size_t n = cells.size() / n_values, m = (size_t) n_values + 1;
    latent_look res;
    if (n < 4 * m || made.size() != n * n_out) { return res; }
    std::vector<double> a(m * m, 0.0), b(m * n_out, 0.0);
    const size_t every = std::max<size_t>(1, n / 20000); // so many are plenty for a few hundred unknowns
    size_t n_used = 0;
    for (size_t i = 0; i < n; i += every, n_used++) {
        const float * x = &cells[i * n_values];
        auto at = [&](size_t k) { return k < (size_t) n_values ? (double) x[k] : 1.0; };
        for (size_t r = 0; r < m; r++) {
            for (size_t c = 0; c <= r; c++) { a[r * m + c] += at(r) * at(c); }
            for (int o = 0; o < n_out; o++) { b[r * n_out + o] += at(r) * made[i * n_out + o]; }
        }
    }
    for (size_t r = 0; r + 1 < m; r++) { a[r * m + r] += 1e-2 * n_used; } // values that never changed in this one stay without weight
    for (size_t r = 0; r < m; r++) { // Cholesky
        for (size_t c = 0; c <= r; c++) {
            double sum = a[r * m + c];
            for (size_t k = 0; k < c; k++) { sum -= a[r * m + k] * a[c * m + k]; }
            if (r == c && !(sum > 0.0)) { return res; }
            a[r * m + c] = r == c ? std::sqrt(sum) : sum / a[c * m + c];
        }
    }
    res.n_values = n_values;
    res.n_out    = n_out;
    res.weights.resize(m * n_out);
    for (int o = 0; o < n_out; o++) {
        std::vector<double> y(m);
        for (size_t r = 0; r < m; r++) {
            y[r] = b[r * n_out + o];
            for (size_t k = 0; k < r; k++) { y[r] -= a[r * m + k] * y[k]; }
            y[r] /= a[r * m + r];
        }
        for (size_t r = m; r-- > 0;) {
            for (size_t k = r + 1; k < m; k++) { y[r] -= a[k * m + r] * y[k]; }
            y[r] /= a[r * m + r];
        }
        for (size_t r = 0; r < m; r++) { res.weights[o * m + r] = (float) y[r]; }
    }
    return res;
}

// share of the changes of made that the weights explain, 1: all
inline double latent_look_fits(const latent_look & look, const std::vector<float> & cells, const std::vector<float> & made) {
    const size_t n = look.empty() ? 0 : cells.size() / look.n_values;
    std::vector<float> out(look.n_out);
    std::vector<double> mean(look.n_out, 0.0);
    double wrong = 0.0, all = 0.0;
    for (size_t i = 0; i < n * look.n_out; i++) { mean[i % look.n_out] += made[i] / n; }
    for (size_t i = 0; i < n; i++) {
        look.apply(&cells[i * look.n_values], out.data());
        for (int o = 0; o < look.n_out; o++) {
            const double is = made[i * look.n_out + o];
            wrong += (out[o] - is) * (out[o] - is);
            all   += (is - mean[o]) * (is - mean[o]);
        }
    }
    return all > 0.0 ? 1.0 - wrong / all : 0.0;
}

inline std::string latent_look_line(const std::string & name, const latent_look & look) {
    std::string res = "{ \"" + name + "\", { " + std::to_string(look.n_values) + ", " + std::to_string(look.n_out) + ", {";
    for (size_t i = 0; i < look.weights.size(); i++) {
        char v[32];
        std::snprintf(v, sizeof(v), "%.4gf", look.weights[i]);
        std::string s = v;
        if (s.find_first_of(".en") == std::string::npos) { s.insert(s.size() - 1, ".0"); }
        res += (i ? ", " : " ") + s;
    }
    return res + " } } },";
}

// of the decoders that are known: their first picture is seen too. All others are learned from the first one they make
inline const std::map<std::string, latent_look> & latent_looks_known() {
    static const std::map<std::string, latent_look> res = {
#include "latent-looks-fork.inc"
    };
    return res;
}
