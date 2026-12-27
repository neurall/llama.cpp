#pragma once
// fork: the block shape of a 3x3 convolution on tensor cores, calculated from what the card says about itself. tests/test-conv-shape-fork.cpp
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

// fork: the shape of a block. A block reads (BM + BN) * k values for BM * BN * k products: the larger it is, the less comes from the card's memory; but it takes
// more shared memory, so fewer run at once on an SM, and the last wave or the edges stay emptier. The shape whose waves read least wins; nothing here is measured or stored
struct conv2d_shape_fork {
    int bm = 64, bn = 64, bk = 64;
    size_t  shared()  const { return size_t(bm * (bk / 2 + 4) + bk * (bn / 2 + 4)) * 4; }
    int64_t threads(int warp) const { return bm / 16 * warp; }
};
static constexpr conv2d_shape_fork conv2d_shapes_fork[] = { { 64, 64, 64 }, { 64, 128, 64 }, { 128, 64, 64 }, { 128, 128, 64 }, { 128, 128, 32 } };

struct conv2d_card_fork {
    int64_t n_sm, shared, threads; // of the card; shared memory and threads of an SM
    int     warp;
};

// bytes that one place for a block reads until the convolution is done
static inline double conv2d_shape_cost_fork(const conv2d_shape_fork & s, const conv2d_card_fork & c, int64_t pixels, int64_t channels, int64_t batch, int64_t k_total, int64_t split_k) {
    if ((int64_t) s.shared() > c.shared || s.threads(c.warp) > c.threads) {
        return HUGE_VAL; // no block of this shape runs there
    }
    const int64_t per_sm = std::max<int64_t>(1, std::min(c.shared / (int64_t) s.shared(), c.threads / s.threads(c.warp)));
    const int64_t blocks = (pixels + s.bn - 1) / s.bn * ((channels + s.bm - 1) / s.bm) * batch * split_k;
    const int64_t waves  = (blocks + c.n_sm * per_sm - 1) / (c.n_sm * per_sm);
    return double(waves) * per_sm * (s.bm + s.bn) * 2 * (double(k_total) / split_k);
}

static inline conv2d_shape_fork conv2d_best_shape_fork(const conv2d_card_fork & c, int64_t pixels, int64_t channels, int64_t batch, int64_t k_total) {
    conv2d_shape_fork best  = conv2d_shapes_fork[0];
    double            least = conv2d_shape_cost_fork(best, c, pixels, channels, batch, k_total, 1);
    for (const auto & s : conv2d_shapes_fork) {
        const double cost = conv2d_shape_cost_fork(s, c, pixels, channels, batch, k_total, 1);
        if (cost < least) {
            least = cost;
            best  = s;
        }
    }
    return best;
}
