// fork: TBQ3_0, a 3-bit KV format after TurboQuant's idea: K and V rows are rotated (Hadamard, llama-kv-cache attn_rot) so their values are close
// to Gaussian, and a Gaussian is best served by a Lloyd-Max codebook. Per block of 64 values: one f16 scale and eight levels at fixed positions.
// 26 bytes per 64 values (3.25 bits; was 14 bytes per 32 = 3.5 bits: on rotated Gaussian rows the inner-product error is 0.1828 per 64 against
// 0.1804 per 32 and 0.1846 per 128, so one scale per 64 keeps nearly all of it; every head size in use is a multiple of 64).
// Measured with 32-value blocks on Gaussian / Student-t(6) data (2026-12-09): MSE 0.0258 / 0.0381 against a uniform 3-bit grid's 0.0316 / 0.0462 at the same bits, and one scale per 576-value head 0.0339 / 0.0577 at 3.03 bits.
// Layout: index i of value j = low 2 bits from qs[j/4] (bits 2*(j%4)), high bit from qh (bit j). Pure functions, shared by the CPU reference,
// set_rows and the CUDA loaders (TBQ_HD = __host__ __device__ under nvcc).
#pragma once

#include <stdint.h>
#include <math.h>

#if defined(__CUDACC__) || defined(__HIPCC__)   // HIP clang defines __HIPCC__, not __CUDACC__ (the W10 HIP module failed: host function called from device)
#define TBQ_HD __host__ __device__ __forceinline__
#else
#define TBQ_HD static inline
#endif

// values per block (one f16 scale each): a multiple of 32, a test build may set -DQK_TBQ3_FORK=128 (3.125 bits; heads a multiple of 128 only)
#ifndef QK_TBQ3_FORK
#define QK_TBQ3_FORK 64
#endif
#define QK_TBQ3 QK_TBQ3_FORK

// Lloyd-Max levels of N(0, 1) for 8 cells, ascending. The int8 copy for int8 Q·K: the unit with the least worst relative error over the levels
// (searched over outer levels 60 .. 127: 114 gives 0.27 %; 127 would put the inner level 3 % off)
#define TBQ3_LEVELS { -2.1520f, -1.3439f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3439f, 2.1520f }
#define TBQ3_LEVELS_I8 { -114, -71, -40, -13, 13, 40, 71, 114 }
#define TBQ3_I8_UNIT (2.1520f / 114.0f)   // an int8 level times this is (nearly) the float level
// int4 emulation of the int8 path (GGML_CUDA_FATTN_KQ_I4EMU): the levels as the odd integers of s4, one unit for all, fitted by least squares to the
// Lloyd-Max levels 0.2451, 0.756, 1.3439, 2.152 with Gaussian bin weights: unit 0.2763, added MSE 0.0062 (the Lloyd-Max MSE is 0.0346)
#define TBQ3_LEVELS_I4 { -7, -5, -3, -1, 1, 3, 5, 7 }
#define TBQ3_I4_UNIT 0.2763f

TBQ_HD float tbq3_level(const int i) {
    const float lv[8] = TBQ3_LEVELS;
    return lv[i & 7];
}

// the cell of v / d: the midpoints between levels are the thresholds (3 compares, no search over levels)
TBQ_HD int tbq3_cell(const float x) {
    const float m[7] = { -1.74795f, -1.04995f, -0.50055f, 0.0f, 0.50055f, 1.04995f, 1.74795f };
    int i = x >= m[3] ? 4 : 0;
    i += x >= m[i + 1] ? 2 : 0;
    i += x >= m[i] ? 1 : 0;
    return i;
}

TBQ_HD int tbq3_index(const uint8_t * qs, const uint8_t * qh, const int j) {
    return ((qs[j >> 2] >> (2*(j & 3))) & 3) | (((qh[j >> 3] >> (j & 7)) & 1) << 2);
}

// TBQ3_NORM_FIX=1 (build flag, default 0): the stored scale keeps the block's norm, d = ||x|| / ||levels[idx]||, instead of the least-squares pick.
// Gaussian rows, 2026-12-09: inner-product slope -2.9 % -> -1.4 %, error the same (MSE 0.0294 -> 0.0295, per 64).
#ifndef TBQ3_NORM_FIX
#define TBQ3_NORM_FIX 0
#endif

// the scale that gives the dequantized block the norm of x (0 for an all-zero block)
TBQ_HD float tbq3_norm_scale(const float * x, const uint8_t * qs, const uint8_t * qh) {
    float nx = 0.0f, nl = 0.0f;
    for (int j = 0; j < QK_TBQ3; ++j) {
        const float l = tbq3_level(tbq3_index(qs, qh, j));
        nx += x[j]*x[j];
        nl += l*l;
    }
    return nx > 0.0f ? sqrtf(nx / nl) : 0.0f;
}

// one block: the scale that minimizes the squared error among rms * (0.70 .. 1.30, 13 steps), then the cells. Returns the scale; writes qs[QK_TBQ3/4], qh[QK_TBQ3/8].
// The scan is a search over the block's own spread (the measured MSE gain over rms alone: 0.0325 -> 0.0258), not a cap.
TBQ_HD float tbq3_quantize_block(const float * x, uint8_t * qs, uint8_t * qh) {
    float ss = 0.0f;
    for (int j = 0; j < QK_TBQ3; ++j) {
        ss += x[j]*x[j];
    }
    const float rms = sqrtf(ss / QK_TBQ3);
    float best_d = 0.0f, best_e = INFINITY;
    if (rms > 0.0f) {
        for (int s = 0; s < 13; ++s) {
            const float d = rms * (0.70f + 0.05f*s);
            const float id = 1.0f / d;
            float e = 0.0f;
            for (int j = 0; j < QK_TBQ3; ++j) {
                const float r = x[j] - d*tbq3_level(tbq3_cell(x[j]*id));
                e += r*r;
            }
            if (e < best_e) {
                best_e = e;
                best_d = d;
            }
        }
    }
    for (int k = 0; k < QK_TBQ3/4; ++k) {
        qs[k] = 0;
    }
    for (int k = 0; k < QK_TBQ3/8; ++k) {
        qh[k] = 0;
    }
    const float id = best_d > 0.0f ? 1.0f / best_d : 0.0f;
    for (int j = 0; j < QK_TBQ3; ++j) {
        const int i = best_d > 0.0f ? tbq3_cell(x[j]*id) : 4;   // an all-zero block: any index, the scale is 0
        qs[j >> 2] |= (uint8_t) ((i & 3) << (2*(j & 3)));
        qh[j >> 3] |= (uint8_t) (((i >> 2) & 1) << (j & 7));
    }
#if TBQ3_NORM_FIX
    return best_d > 0.0f ? tbq3_norm_scale(x, qs, qh) : 0.0f;
#else
    return best_d;
#endif
}

TBQ_HD void tbq3_dequantize_block(const float d, const uint8_t * qs, const uint8_t * qh, float * y) {
    for (int j = 0; j < QK_TBQ3; ++j) {
        y[j] = d * tbq3_level(tbq3_index(qs, qh, j));
    }
}
