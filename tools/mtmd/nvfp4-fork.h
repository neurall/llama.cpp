#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

// Published NVFP4 matrices (4-bit floats, an E4M3 scale for each 16 values, one more scale for the matrix) as rows of ggml's blocks: the same numbers in another order, of the same size.
// The scale of the matrix is not in the blocks: the product is multiplied with it.

// where the scale of 16 values of a row lies in the file: tiles of 128 rows by 4 scales, in the order that the kernels of the publisher read
inline int64_t nvfp4_scale_at(int64_t row, int64_t group, int64_t groups_in_row) {
    return row / 128 * 128 * groups_in_row + group / 4 * 512 + row % 32 * 16 + row % 128 / 32 * 4 + group % 4;
}

// n_rows rows of n values: values[n / 2 a row] with the first of two in the high half of a byte, scales as above. To n / 64 blocks a row: 4 scales, then of each 16 values the first 8 in the
// low halves and the last 8 in the high ones
inline void nvfp4_to_blocks(const uint8_t * values, const uint8_t * scales, int64_t n_rows, int64_t n, uint8_t * out) {
    if (n % 64 != 0 || n_rows % 128 != 0) {
        throw std::runtime_error("NVFP4: a matrix of " + std::to_string(n_rows) + " rows of " + std::to_string(n) + " values is not made of whole tiles");
    }
    for (int64_t row = 0; row < n_rows; row++) {
        for (int64_t block = 0; block < n / 64; block++, out += 36) {
            for (int i = 0; i < 4; i++, values += 8) {
                out[i] = scales[nvfp4_scale_at(row, 4 * block + i, n / 16)];
                uint8_t * to = out + 4 + 8 * i;
                for (int j = 0; j < 4; j++) {
                    to[2 * j]     = (uint8_t) (values[j] >> 4  | (values[4 + j] & 0xF0));
                    to[2 * j + 1] = (uint8_t) ((values[j] & 15) | values[4 + j] << 4);
                }
            }
        }
    }
}
