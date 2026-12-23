#pragma once
#include "ggml.h"
#include <array>

// fork: ERNIE's MultiMax over the draft's logits, l + t0*relu(r0 - l) + t1*relu(l - r1) + t2*relu(r2 - l)^2 + t3*relu(l - r3)^2 (mm: r[4], t[4]). It is not
// monotone, so the chain's argmax reads it too. -inf rows (tokens that are no candidates) stay -inf: clamped, their squares would be inf - inf
static inline ggml_tensor * dspark_multimax_fork(ggml_context * ctx0, ggml_tensor * logits, const std::array<float, 8> & mm) {
    ggml_tensor * x   = ggml_clamp(ctx0, logits, -1e18f, 1e18f);
    const auto above = [&](float sign, float r) { return ggml_relu(ctx0, ggml_scale_bias(ctx0, x, sign, -sign*r)); };
    ggml_tensor * out = ggml_add(ctx0, x, ggml_scale(ctx0, above(-1.0f, mm[0]), mm[4]));
    out = ggml_add(ctx0, out, ggml_scale(ctx0, above(1.0f, mm[1]), mm[5]));
    out = ggml_add(ctx0, out, ggml_scale(ctx0, ggml_sqr(ctx0, above(-1.0f, mm[2])), mm[6]));
    out = ggml_add(ctx0, out, ggml_scale(ctx0, ggml_sqr(ctx0, above(1.0f, mm[3])), mm[7]));
    return ggml_add(ctx0, out, ggml_sub(ctx0, logits, x));
}
