#pragma once
// fork: the pure parts of the lazy row tables (llama-rowread-fork.cpp), here so tests/test-rowread-fork.cpp checks them without the engine.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>

// rows u (sorted, distinct) into dst (row k at dst + k*rs) from a read-ahead: ju sorted and distinct, row j's bytes at jd + j*rs. Copies every row the read-ahead
// holds and returns the indexes k into u of the rows it lacks, ascending (the caller reads those itself).
static inline std::vector<size_t> rowread_take(const std::vector<int32_t> & ju, const uint8_t * jd, const std::vector<int32_t> & u, size_t rs, uint8_t * dst) {
    std::vector<size_t> miss;
    size_t j = 0;
    for (size_t k = 0; k < u.size(); ++k) {
        while (j < ju.size() && ju[j] < u[k]) { ++j; }
        if (j < ju.size() && ju[j] == u[k]) { memcpy(dst + k*rs, jd + j*rs, rs); } else { miss.push_back(k); }
    }
    return miss;
}

// the rows of a whole prompt call, ids in token order, cut into reads of at most `per` ids each: every row once, in the first read that needs it, each read ascending.
// The passes of the call take their rows in that order, so a read is done before its pass starts as long as the drive keeps up with the cards.
static inline std::vector<std::vector<int32_t>> rowread_call_reads(const int32_t * ids, size_t n, size_t per) {
    std::vector<uint64_t> k(n);   // row, then the read it is first asked in
    for (size_t i = 0; i < n; ++i) { k[i] = (uint64_t) (uint32_t) ids[i] << 32 | (uint64_t) (i / per); }
    std::sort(k.begin(), k.end());
    std::vector<std::vector<int32_t>> r(n ? (n - 1) / per + 1 : 0);
    for (size_t i = 0; i < n; ++i) {
        if (i == 0 || k[i] >> 32 != k[i - 1] >> 32) { r[(size_t) (uint32_t) k[i]].push_back((int32_t) (k[i] >> 32)); }
    }
    return r;
}

// the rows of u (sorted, distinct) that `have` (sorted, distinct) lacks, ascending
static inline std::vector<int32_t> rowread_minus(const std::vector<int32_t> & u, const std::vector<int32_t> & have) {
    std::vector<int32_t> r;
    std::set_difference(u.begin(), u.end(), have.begin(), have.end(), std::back_inserter(r));
    return r;
}

// the whole table in RAM, filled from its first row on: how many of u (ascending) lie in the first `have` bytes of it
static inline size_t rowread_loaded(const int32_t * u, size_t n, size_t rs, uint64_t have) {
    return (size_t) (std::partition_point(u, u + n, [&](int32_t r) { return ((uint64_t) r + 1)*rs <= have; }) - u);
}
