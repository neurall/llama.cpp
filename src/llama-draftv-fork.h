#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

// fork: a DFlash/DSpark draft whose V passes F16's ceiling (Ergo's: up to 1.9M). The CUDA attention converts every V cache (F16, BF16, Q8_0, F32) to F16 for its
// kernels: above 65504 it is Inf, the layer's output NaN and the draft guesses without its context. So V is stored divided by a power of two and attention's
// output multiplied by it: attention is linear in V. The divisor comes from the draft's weights, per layer: the smallest that fits, so small values keep their bits

// the largest |V| a layer can write: V = W (g * x), x RMS-normalized over n values (|x| = sqrt(n)), g the norm's weights (null: 1), so |V_i| <= sqrt(n) |W_i * g|
static inline double llama_draft_v_max_fork(const float * w, const float * g, int64_t n, int64_t rows) {
    double most = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) { const double v = double(w[r*n + i]) * (g ? g[i] : 1.0f); s += v*v; }
        most = std::max(most, s);
    }
    return std::sqrt(most * double(n));
}

static inline float llama_draft_v_div_fork(double v_max) {
    float div = 1.0f;
    while (std::isfinite(v_max) && v_max / div > 65504.0) { div *= 2.0f; }
    return div;
}
