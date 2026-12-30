#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

// Published int8 matrices whose rows were turned before they were rounded ("convrot"): every group of 4^k values of a row times a symmetric
// orthogonal matrix, the k-fold product of H4. The same turn again gives the row back, so that the usual kernels can use the matrix.

inline void convrot_turn(float * row, int64_t n, int64_t group) {
    int64_t power = 1;
    while (power < group) { power *= 4; }
    if (group < 4 || power != group || n % group != 0) {
        throw std::runtime_error("int8 convrot: a row of " + std::to_string(n) + " values in groups of " + std::to_string(group));
    }
    for (int64_t g = 0; g < n; g += group) {
        for (int64_t step = 1; step < group; step *= 4) {
            for (int64_t i = 0; i < group; i += 4 * step) {
                for (int64_t j = g + i; j < g + i + step; j++) {
                    const float a = row[j], b = row[j + step], c = row[j + 2 * step], d = row[j + 3 * step];
                    row[j]            = 0.5f * ( a + b + c - d);
                    row[j + step]     = 0.5f * ( a + b - c + d);
                    row[j + 2 * step] = 0.5f * ( a - b + c + d);
                    row[j + 3 * step] = 0.5f * (-a + b + c + d);
                }
            }
        }
    }
}

// a row as published (int8, one scale) into the values of the matrix; group 0: it was not turned
inline void convrot_row(const int8_t * in, float scale, int64_t n, int64_t group, float * out) {
    for (int64_t i = 0; i < n; i++) { out[i] = scale * in[i]; }
    if (group > 0) { convrot_turn(out, n, group); }
}
