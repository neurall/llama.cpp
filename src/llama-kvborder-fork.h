// fork: --moe kv-border=1 (debug; user 2026-12-07: "focus on instrumenting kv move and growth borders and poison, check kernels"; bug-log 29). The KV zone's
// growing rows are hashed per cell row and per column (a column: one `unit` of the combined row, the grain the records are placed on) before and after each
// prompt graph and between graphs. A graph may change only the rows of its own cells; between two graphs nothing may change the rows (a zone move keeps the
// content, only its place changes); the rows past the cells in use stay zero (the pad the attention reads). A change outside those rules names its row (the
// cell), its column (the record and the byte in the combined row) and when it happened. Pure: tests/test-kvborder-fork.cpp.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace kvb {
struct snap {
    size_t rows = 0, cols = 0, col_b = 0;   // rows hashed, columns per row, bytes per column
    std::vector<uint64_t> h;                 // [row * cols + col]
    std::vector<uint8_t> nz;                 // [row]: a byte of the row is not zero
    void reset(size_t r, size_t c, size_t cb) { rows = r; cols = c; col_b = cb; h.assign(r * c, 0); nz.assign(r, 0); }
};
inline uint64_t hash_bytes(const uint8_t * p, size_t n) {   // four lanes over 8-byte words, the tail byte by byte
    uint64_t a = 0x9E3779B97F4A7C15ull, b = 0xC2B2AE3D27D4EB4Full, c = 0x165667B19E3779F9ull, d = 0x27D4EB2F165667C5ull;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w[4]; memcpy(w, p + i, 32);
        a = (a ^ w[0]) * 0x100000001B3ull; b = (b ^ w[1]) * 0x100000001B3ull; c = (c ^ w[2]) * 0x100000001B3ull; d = (d ^ w[3]) * 0x100000001B3ull;
    }
    for (; i < n; ++i) { a = (a ^ p[i]) * 0x100000001B3ull; }
    return a ^ (b << 1) ^ (c << 2) ^ (d << 3) ^ (uint64_t) n;
}
// rows [row0, row0 + n) of R bytes each, at `data` (one after another), into s
inline void add_rows(snap & s, const uint8_t * data, size_t row0, size_t n, size_t R) {
    for (size_t r = 0; r < n && row0 + r < s.rows; ++r) {
        const uint8_t * row = data + r * R;
        bool any = false;
        for (size_t c = 0; c < s.cols; ++c) {
            const size_t o = c * s.col_b, len = o + s.col_b <= R ? s.col_b : (o < R ? R - o : 0);
            s.h[(row0 + r) * s.cols + c] = hash_bytes(row + o, len);
        }
        for (size_t k = 0; k < R && !any; ++k) { any = row[k] != 0; }
        s.nz[row0 + r] = any;
    }
}
struct hit { bool found = false; size_t row = 0, col = 0, n_rows = 0; };
// the first row and column that differ between a and b over their common rows, rows [allow_lo, allow_hi) passed by; n_rows: how many rows differ
inline hit diff(const snap & a, const snap & b, size_t allow_lo, size_t allow_hi) {
    hit x;
    if (a.cols != b.cols || a.col_b != b.col_b) { return x; }
    const size_t n = a.rows < b.rows ? a.rows : b.rows;
    for (size_t r = 0; r < n; ++r) {
        if (r >= allow_lo && r < allow_hi) { continue; }
        for (size_t c = 0; c < a.cols; ++c) {
            if (a.h[r * a.cols + c] != b.h[r * b.cols + c]) {
                if (!x.found) { x.found = true; x.row = r; x.col = c; }
                x.n_rows++;
                break;
            }
        }
    }
    return x;
}
// the first row at or past `from` that is not all zero; s.rows: none
inline size_t first_nonzero(const snap & s, size_t from) {
    for (size_t r = from; r < s.rows; ++r) { if (s.nz[r]) { return r; } }
    return s.rows;
}
}
