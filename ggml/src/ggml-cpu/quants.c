#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "vec.h"
#include "ggml-quants.h"
#include "quants.h"
#include "ggml-tbq-fork.h"

#include "arch-fallback.h"

#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdlib.h> // for qsort
#include <math.h>
#include <stdio.h>  // for GGML_ASSERT

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S 1e-8f
#define GROUP_MAX_EPS_IQ1_M 1e-7f
#define GROUP_MAX_EPS_IQ1_S 1e-12f

#define UNUSED GGML_UNUSED

void quantize_row_q1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q1_0_ref(x, y, k);
}

void quantize_row_q2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q2_0_ref(x, y, k);
}

// fork: TBQ3_0 (ggml-tbq-fork.h)
void quantize_row_tbq3_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_tbq3_0_ref(x, (block_tbq3_0 *) y, k);
}

void ggml_vec_dot_tbq3_0_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bs); UNUSED(bx); UNUSED(by);
    const block_tbq3_0 * GGML_RESTRICT x = (const block_tbq3_0 *) vx;
    const float        * GGML_RESTRICT y = (const float *) vy;
    float sum = 0.0f;
    for (int i = 0; i < n / QK_TBQ3_0; ++i) {
        float b = 0.0f;
        for (int j = 0; j < QK_TBQ3_0; ++j) {
            b += tbq3_level(tbq3_index(x[i].qs, x[i].qh, j)) * y[i*QK_TBQ3_0 + j];
        }
        sum += GGML_CPU_FP16_TO_FP32(x[i].d) * b;
    }
    *s = sum;
}

void quantize_row_ptq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_ptq1_0_ref(x, y, k);
}

void quantize_row_q4_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_0_ref(x, y, k);
}

void quantize_row_q4_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_1_ref(x, y, k);
}

void quantize_row_q5_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_0_ref(x, y, k);
}

void quantize_row_q5_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_1_ref(x, y, k);
}

void quantize_row_q8_0_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    if (ggml_cpu_gpu_shape()) { quantize_row_q8_0_gpu_shape(x, y, k); return; }
    quantize_row_q8_0_ref(x, y, k);
}

void quantize_row_q8_1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_1_ref(x, y, k);
}

void quantize_row_mxfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_mxfp4_ref(x, y, k);
}

void quantize_row_nvfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_nvfp4_ref(x, y, k);
}

void quantize_row_f8_e4m3(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_f8_e4m3_ref(x, y, k);
}

//
// 2-6 bit quantization in super-blocks
//

//========================- 2-bit (de)-quantization

void quantize_row_q2_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q2_K_ref(x, vy, k);
}

//========================= 3-bit (de)-quantization

void quantize_row_q3_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q3_K_ref(x, vy, k);
}

// ====================== 4-bit (de)-quantization

void quantize_row_q4_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q4_K * GGML_RESTRICT y = vy;
    quantize_row_q4_K_ref(x, y, k);
}

// ====================== 5-bit (de)-quantization

void quantize_row_q5_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q5_K * GGML_RESTRICT y = vy;
    quantize_row_q5_K_ref(x, y, k);
}

// ====================== 6-bit (de)-quantization

void quantize_row_q6_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q6_K * GGML_RESTRICT y = vy;
    quantize_row_q6_K_ref(x, y, k);
}

// ====================== Ternary (de)-quantization (BitNet b1.58 and TriLMs)

void quantize_row_tq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq1_0 * GGML_RESTRICT y = vy;
    quantize_row_tq1_0_ref(x, y, k);
}

void quantize_row_tq2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq2_0 * GGML_RESTRICT y = vy;
    quantize_row_tq2_0_ref(x, y, k);
}

//===================================== Q8_K ==============================================

void quantize_row_q8_K_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_K_ref(x, y, k);
}

//===================================== Dot products =================================

void ggml_vec_dot_q1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q1_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT bits = &x[i].qs[k * 4];
            const int8_t  * GGML_RESTRICT qy   = yb->qs;

            for (int b = 0; b < 4; ++b, qy += 8) {
                const unsigned mask = bits[b];
                sumi_block += ((mask & 0x01) ? qy[0] : -qy[0])
                           +  ((mask & 0x02) ? qy[1] : -qy[1])
                           +  ((mask & 0x04) ? qy[2] : -qy[2])
                           +  ((mask & 0x08) ? qy[3] : -qy[3])
                           +  ((mask & 0x10) ? qy[4] : -qy[4])
                           +  ((mask & 0x20) ? qy[5] : -qy[5])
                           +  ((mask & 0x40) ? qy[6] : -qy[6])
                           +  ((mask & 0x80) ? qy[7] : -qy[7]);
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}


// GPU-shaped dot products (GGML_CPU_GPU_SHAPE=1): the CPU adds the block terms in the order the CUDA decode kernels do, so a CPU-computed matmul gives
// the same float bits as the GPU one and greedy runs do not diverge on a cache miss. Shapes copied from the sm_86 SASS of mul_mat_vec_q (Q8_0, 4 warps,
// one block per row) and mul_mat_vec_q_moe (Q2_0, one warp): each lane keeps one fused multiply-add chain over its blocks, then the lanes are reduced.
// The switch can be flipped while the process runs (ggml_cpu_set_gpu_shape: the MoE cache's control file knob GPU_SHAPE, --moe gpu-shape=N). The value is an int
// that is only written between graph computes, so every op of one compute sees the same value.
static volatile int ggml_cpu_gpu_shape_on = -1;

int ggml_cpu_gpu_shape(void) {
    int on = ggml_cpu_gpu_shape_on;
    if (on < 0) {
        const char * e = getenv("GGML_CPU_GPU_SHAPE");
        on = e && atoi(e) != 0;
        ggml_cpu_gpu_shape_on = on;
    }
    return on;
}

void ggml_cpu_set_gpu_shape(int on) {
    ggml_cpu_gpu_shape_on = on != 0;
}

static float ggml_gpu_shape_reduce(float * lane) {
    for (int off = 16; off > 0; off >>= 1) {
        float t[32];
        for (int l = 0; l < 32; l++) t[l] = lane[l] + lane[l ^ off];
        for (int l = 0; l < 32; l++) lane[l] = t[l];
    }
    return lane[0];
}

// activation quantization as the CUDA kernel: scale d = amax/127, q = round(x/d) with a true division (the CPU loop multiplies by 1/d or 127/amax)
void quantize_row_q8_0_gpu_shape(const float * GGML_RESTRICT x, block_q8_0 * GGML_RESTRICT y, int64_t k) {
    const int nb = k / QK8_0;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; j++) amax = MAX(amax, fabsf(x[i*QK8_0 + j]));
        const float d = amax / 127.0f;
        y[i].d = GGML_FP32_TO_FP16(d);
        for (int j = 0; j < QK8_0; ++j) y[i].qs[j] = d ? (int8_t) roundf(x[i*QK8_0 + j] / d) : 0;
    }
}

void ggml_vec_dot_q8_0_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    const int nb = n / QK8_0;
    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;
    float tmp[4][32] = {{0}};      // [warp][lane]
    for (int b = 0; b < nb; b++) {
        const float dd = GGML_CPU_FP16_TO_FP32(x[b].d) * GGML_CPU_FP16_TO_FP32(y[b].d);
        for (int c = 0; c < 4; c++) {
            int sumi = 0;
            for (int j = 0; j < 8; j++) sumi += x[b].qs[c*8 + j] * y[b].qs[c*8 + j];
            const int tid = (b % 32)*4 + c;
            float * t = &tmp[tid / 32][tid % 32];
            *t = fmaf(dd, (float) sumi, *t);
        }
    }
    float lane[32];
    for (int l = 0; l < 32; l++) lane[l] = ((tmp[1][l] + tmp[0][l]) + tmp[2][l]) + tmp[3][l];
    *s = ggml_gpu_shape_reduce(lane);
}

void ggml_vec_dot_q2_0_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    const int nb = n / QK2_0;
    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;
    float lane[32] = {0};
    for (int b = 0; b < nb; b++) {
        const float d2 = GGML_CPU_FP16_TO_FP32(x[b].d);
        for (int c = 0; c < 2; c++) {
            const block_q8_0 * yb = &y[b*2 + c];
            int sumi = 0;
            for (int j = 0; j < 32; j++) sumi += ((int) ((x[b].qs[c*8 + j/4] >> (2*(j%4))) & 3) - 1) * yb->qs[j];
            const int tid = (b % 16)*2 + c;
            // the CUDA expert kernel rounds the product and then adds: not a fused multiply-add (checked against its output); the empty asm keeps the compiler from fusing them
            float prod = (d2 * GGML_CPU_FP16_TO_FP32(yb->d)) * (float) sumi;
#if defined(__x86_64__)
            __asm__ volatile("" : "+x"(prod));
#endif
            lane[tid] = lane[tid] + prod;
        }
    }
    *s = ggml_gpu_shape_reduce(lane);
}


// ---- GPU-shaped dots of the IQ family -------------------------------------------------------------------------------------------------------------------
// The CUDA kernel (mul_mat_vec_q) gives each thread one slice of a block (iqs = vdr*chunk) and keeps one running float sum per thread; the integer part of a
// slice is exact, so only the float order matters. A term is d*sumi with d = half(x.d)*half(y.d) rounded; threads are (b % blocks_per_iter)*threads_per_block
// + chunk, a warp is 32 of them, the warps are added one after the other and the lanes by an xor tree. The activation is the Q8_0 row of the GPU quantizer.
// a term is a*b: dd*sumi for the IQ types, (value, 1) where the kernel returns a finished float
typedef void (*gs_term_fn)(const void * xb, const block_q8_0 * y8, int iqs, float * a, float * b);

static void gs_dot(int nb, size_t xbytes, int q8_per_block, int tpb, int vdr, int nwarps, int fused, gs_term_fn fn, const void * vx, const block_q8_0 * y, float * s) {
    const int bpi = nwarps*32/tpb;   // blocks per iteration of the whole thread block
    float tmp[4][32] = {{0}};
    for (int b = 0; b < nb; b++) {
        for (int c = 0; c < tpb; c++) {
            float ta, tb;
            fn((const char *) vx + (size_t) b*xbytes, y + (size_t) b*q8_per_block, vdr*c, &ta, &tb);
            const int tid = (b % bpi)*tpb + c;
            float * t = &tmp[tid / 32][tid % 32];
            if (fused) {
                *t = fmaf(ta, tb, *t);
            } else {
                float prod = ta * tb;
#if defined(__x86_64__)
                __asm__ volatile("" : "+x"(prod));
#endif
                *t = *t + prod;
            }
        }
    }
    float lane[32];
    for (int l = 0; l < 32; l++) {
        float v = tmp[0][l];
        for (int w = 1; w < nwarps; w++) v += tmp[w][l];
        lane[l] = v;
    }
    *s = ggml_gpu_shape_reduce(lane);
}

// signs of 8 weights from the 7-bit field the GPU unpacks (the 8th is the parity), bit i = weight i
static inline uint32_t gs_ksigns(uint32_t v) {
    v &= 0x7F;
    uint32_t p = v; p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;   // parity, portable to MSVC
    return v | ((p & 1) << 7);
}

static inline int gs_dot4(const uint8_t * grid, uint32_t signs, const int8_t * q) {
    int r = 0;
    for (int j = 0; j < 4; j++) { const int w = (int8_t) grid[j]; r += ((signs >> j) & 1 ? -w : w) * q[j]; }
    return r;
}

static void gs_term_iq4_nl(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_iq4_nl * x = xb;
    int sumi = 0;
    for (int l = 0; l < 2; l++) {
        for (int j = 0; j < 4; j++) {
            const uint8_t q = x->qs[4*(iqs + l) + j];
            sumi += kvalues_iq4nl[q & 0xF]*y8->qs[4*(iqs + l) + j] + kvalues_iq4nl[q >> 4]*y8->qs[16 + 4*(iqs + l) + j];
        }
    }
    *ta = GGML_CPU_FP16_TO_FP32(x->d) * GGML_CPU_FP16_TO_FP32(y8->d);
    *tb = (float) sumi;
}

static void gs_term_iq3_xxs(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_iq3_xxs * x = xb;
    const uint8_t * q3 = x->qs + 4*iqs;
    uint32_t aux32; memcpy(&aux32, x->qs + QK_K/4 + 2*iqs, 4);
    const block_q8_0 * yb = &y8[iqs/2];
    int sumi = 0;
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t g0 = iq3xxs_grid[q3[l0 + 0]], g1 = iq3xxs_grid[q3[l0 + 1]];
        const uint32_t signs = gs_ksigns(aux32 >> (7*l0/2));
        sumi += gs_dot4((const uint8_t *) &g0, signs,      yb->qs + 4*l0);
        sumi += gs_dot4((const uint8_t *) &g1, signs >> 4, yb->qs + 4*(l0 + 1));
    }
    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/2;
    *ta = GGML_CPU_FP16_TO_FP32(x->d) * GGML_CPU_FP16_TO_FP32(yb->d);
    *tb = (float) sumi;
}

static void gs_term_iq2_s(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_iq2_s * x = xb;
    const uint8_t * qs = x->qs + 2*iqs;
    const int qh = x->qh[iqs/2];
    const uint8_t * sp = x->qs + QK_K/8 + 2*iqs;
    const int ls0 = x->scales[iqs/2] & 0x0F, ls1 = x->scales[iqs/2] >> 4;
    const block_q8_0 * yb = &y8[iqs/2];
    int sumi0 = 0, sumi1 = 0;
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint64_t grid = iq2s_grid[qs[l0/2] | ((qh << (8 - l0)) & 0x300)];
        const uint8_t * g = (const uint8_t *) &grid;
        const uint32_t sg = sp[l0/2];
        const int a = gs_dot4(g, sg, yb->qs + 4*l0) + gs_dot4(g + 4, sg >> 4, yb->qs + 4*(l0 + 1));
        if (l0 < 4) sumi0 += a; else sumi1 += a;
    }
    *tb = (float) ((sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4);
    *ta = GGML_CPU_FP16_TO_FP32(x->d) * GGML_CPU_FP16_TO_FP32(yb->d);
}

static void gs_term_iq3_s(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_iq3_s * x = xb;
    const uint8_t * qs = x->qs + 4*iqs;
    const int qh = x->qh[iqs/2];
    const uint8_t * sp = x->signs + 2*iqs;
    const block_q8_0 * yb = &y8[iqs/2];
    int sumi = 0;
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t g0 = iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
        const uint32_t g1 = iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
        const uint32_t sg = sp[l0/2];
        sumi += gs_dot4((const uint8_t *) &g0, sg,      yb->qs + 4*l0);
        sumi += gs_dot4((const uint8_t *) &g1, sg >> 4, yb->qs + 4*(l0 + 1));
    }
    sumi *= 1 + 2*((x->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
    *ta = GGML_CPU_FP16_TO_FP32(x->d) * GGML_CPU_FP16_TO_FP32(yb->d);
    *tb = (float) sumi;
}

static inline int gs_int(const void * base, int i) { int v; memcpy(&v, (const char *) base + 4*i, 4); return v; }

// int8 x 4 lanes dot product of two packed ints (dp4a without the accumulate)
static inline int gs_dp4a(int a, int b, int c) {
    return c + (int8_t)(a      )*(int8_t)(b      ) + (int8_t)(a >>  8)*(int8_t)(b >>  8)
             + (int8_t)(a >> 16)*(int8_t)(b >> 16) + (int8_t)(a >> 24)*(int8_t)(b >> 24);
}

// the last step of the Q2_K / Q4_K kernels, "dx*sumf_d - dy*sumf_m": nvcc made fma(dx, sumf_d, -(dy*sumf_m)) (the other two forms were tried against the GPU's bits)
static inline float gs_dm_combine(float dx, float sd, float dy, float sm) {
    return fmaf(dx, sd, -(dy*sm));
}

static void gs_term_mxfp4(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_mxfp4 * x = xb;
    int sumi = 0;
    for (int l = 0; l < 2; l++) {
        for (int j = 0; j < 4; j++) {
            const uint8_t q = x->qs[4*(iqs + l) + j];
            sumi += kvalues_mxfp4[q & 0xF]*y8->qs[4*(iqs + l) + j] + kvalues_mxfp4[q >> 4]*y8->qs[16 + 4*(iqs + l) + j];
        }
    }
    *ta = GGML_E8M0_TO_FP32_HALF(x->e) * GGML_CPU_FP16_TO_FP32(y8->d);
    *tb = (float) sumi;
}

static void gs_term_iq4_xs(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_iq4_xs * x = xb;
    const block_q8_0 * yb = &y8[iqs/4];
    int sumi = 0;
    for (int j = 0; j < 4; j++) {
        for (int k = 0; k < 4; k++) {
            const uint8_t q = x->qs[4*(iqs + j) + k];
            sumi += kvalues_iq4nl[q & 0xF]*yb->qs[4*j + k] + kvalues_iq4nl[q >> 4]*yb->qs[16 + 4*j + k];
        }
    }
    const int ls = ((x->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((x->scales_h >> (iqs/2)) & 0x03) << 4);
    sumi *= ls - 32;
    *ta = GGML_CPU_FP16_TO_FP32(x->d) * GGML_CPU_FP16_TO_FP32(yb->d);
    *tb = (float) sumi;
}

static void gs_term_q2_K(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_q2_K * x = xb;
    const int bq8_offset = 4*(iqs/8);   // QR2_K * (iqs / QI8_1)
    const int iqs8 = iqs % 8;
    int v[2], scales[2], u[8];
    float d8[4];
    for (int j = 0; j < 2; j++) v[j] = gs_int(x->qs, iqs + j);
    const int sc_shift = 8*(iqs8/4);
    scales[0] = gs_int(x->scales, 2*(iqs/8) + 0) >> sc_shift;
    scales[1] = gs_int(x->scales, 2*(iqs/8) + 1) >> sc_shift;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 2; j++) u[2*i + j] = gs_int(y8[bq8_offset + i].qs, iqs8 + j);
        d8[i] = GGML_CPU_FP16_TO_FP32(y8[bq8_offset + i].d);
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 4; i++) {
        const int sc = scales[i/2] >> (16*(i%2));
        int sumi_d = 0, sumi_m = 0;
        for (int j = 0; j < 2; j++) {
            const int vi = (v[j] >> (2*i)) & 0x03030303;
            sumi_d = gs_dp4a(vi,         u[2*i + j], sumi_d);
            sumi_m = gs_dp4a(0x01010101, u[2*i + j], sumi_m);
        }
        sumf_d = fmaf(d8[i], (float) (sumi_d * (sc & 0xF)), sumf_d);
        sumf_m = fmaf(d8[i], (float) (sumi_m * ((sc >> 4) & 0xF)), sumf_m);
    }
    *ta = gs_dm_combine(GGML_CPU_FP16_TO_FP32(x->d), sumf_d, GGML_CPU_FP16_TO_FP32(x->dmin), sumf_m);
    *tb = 1.0f;
}

static void gs_term_q3_K(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_q3_K * x = xb;
    const int bq8_offset = 4*(iqs/8);   // QR3_K * (iqs / (QI3_K/2))
    const int iqs8 = iqs % 8;
    int vl[2], vh[2], scales[3], u[8];
    float d8[4];
    for (int j = 0; j < 2; j++) {
        vl[j] = gs_int(x->qs, iqs + j);
        vh[j] = gs_int(x->hmask, iqs8 + j) >> bq8_offset;
    }
    const int sc_shift = 8*(iqs8/4) + 4*(iqs/8);
    for (int l = 0; l < 3; l++) scales[l] = gs_int(x->scales, l) >> sc_shift;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 2; j++) u[2*i + j] = gs_int(y8[bq8_offset + i].qs, iqs8 + j);
        d8[i] = GGML_CPU_FP16_TO_FP32(y8[bq8_offset + i].d);
    }
    float sumf = 0.0f;
    for (int i = 0; i < 4; i++) {
        const int sc_low  = (scales[i/2] >> (16*(i%2))) & 0x0F;
        const int sc_high = (scales[2] >> (16*(i%2) + 2*(i/2))) & 0x03;
        const int sc = (sc_low | (sc_high << 4)) - 32;
        int sumi = 0;
        for (int j = 0; j < 2; j++) {
            const int vil = (vl[j] >> (2*i)) & 0x03030303;
            const int vih = ((vh[j] >> i) << 2) & 0x04040404;
            sumi = gs_dp4a(vil | vih,  u[2*i + j], sumi);
            sumi = gs_dp4a(0xFCFCFCFC, u[2*i + j], sumi);
        }
        sumf = fmaf(d8[i], (float) (sumi * sc), sumf);
    }
    *ta = GGML_CPU_FP16_TO_FP32(x->d);
    *tb = sumf;
}

static void gs_term_q4_K(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_q4_K * x = xb;
    int v[2], u[4];
    float d8[2];
    const int bq8_offset = 2*((iqs/2)/4);
    const uint8_t * q4 = x->qs + 16*bq8_offset + 4*((iqs/2)%4);
    memcpy(&v[0], q4, 4); memcpy(&v[1], q4 + 16, 4);
    const uint16_t * scales = (const uint16_t *) x->scales;
    const int j = bq8_offset/2, jm = j & 1;
    const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;
    for (int i = 0; i < 2; i++) {
        const block_q8_0 * yi = y8 + bq8_offset + i;
        d8[i] = GGML_CPU_FP16_TO_FP32(yi->d);
        u[2*i + 0] = gs_int(yi->qs, (iqs/2)%4);
        u[2*i + 1] = gs_int(yi->qs, (iqs/2)%4 + 4);
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; i++) {
        const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;
        const int dot1 = gs_dp4a(v1i, u[2*i + 1], gs_dp4a(v0i, u[2*i + 0], 0));
        const int dot2 = gs_dp4a(0x01010101, u[2*i + 1], gs_dp4a(0x01010101, u[2*i + 0], 0));
        sumf_d = fmaf(d8[i], (float) (dot1*sc[i]), sumf_d);
        sumf_m = fmaf(d8[i], (float) (dot2*m[i]),  sumf_m);
    }
    *ta = gs_dm_combine(GGML_CPU_FP16_TO_FP32(x->d), sumf_d, GGML_CPU_FP16_TO_FP32(x->dmin), sumf_m);
    *tb = 1.0f;
}

static void gs_term_q5_K(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_q5_K * x = xb;
    int v[2], h[2], u[4];
    float d8[2];
    const int bq8_offset = 2*((iqs/2)/4);
    const uint8_t * q4 = x->qs + 16*bq8_offset + 4*((iqs/2)%4);
    memcpy(&v[0], q4, 4); memcpy(&v[1], q4 + 16, 4);
    h[0] = gs_int(x->qh, (iqs/2)%4) >> bq8_offset;
    h[1] = gs_int(x->qh, (iqs/2)%4 + 4) >> bq8_offset;
    const uint16_t * scales = (const uint16_t *) x->scales;
    const int j = bq8_offset/2, jm = j & 1;
    const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;
    for (int i = 0; i < 2; i++) {
        const block_q8_0 * yi = y8 + bq8_offset + i;
        d8[i] = GGML_CPU_FP16_TO_FP32(yi->d);
        u[2*i + 0] = gs_int(yi->qs, (iqs/2)%4);
        u[2*i + 1] = gs_int(yi->qs, (iqs/2)%4 + 4);
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; i++) {
        const int v0i = ((v[0] >> (4*i)) & 0x0F0F0F0F) | (((h[0] >> i) << 4) & 0x10101010);
        const int v1i = ((v[1] >> (4*i)) & 0x0F0F0F0F) | (((h[1] >> i) << 4) & 0x10101010);
        const int dot1 = gs_dp4a(v1i, u[2*i + 1], gs_dp4a(v0i, u[2*i + 0], 0));
        const int dot2 = gs_dp4a(0x01010101, u[2*i + 1], gs_dp4a(0x01010101, u[2*i + 0], 0));
        sumf_d = fmaf(d8[i], (float) (dot1*sc[i]), sumf_d);
        sumf_m = fmaf(d8[i], (float) (dot2*m[i]),  sumf_m);
    }
    *ta = gs_dm_combine(GGML_CPU_FP16_TO_FP32(x->d), sumf_d, GGML_CPU_FP16_TO_FP32(x->dmin), sumf_m);
    *tb = 1.0f;
}

static void gs_term_q6_K(const void * xb, const block_q8_0 * y8, int iqs, float * ta, float * tb) {
    const block_q6_K * x = xb;
    const int half = iqs/16, in = iqs%16;   // QI6_K/2 = 16
    const block_q8_0 * yb = y8 + 4*half + in/8;
    const int8_t * scales = x->scales + 8*half + in/4;
    float sumf = 0.0f;
    for (int i = 0; i < 2; i++) {
        int sumi = 0;
        for (int j = 0; j < 2; j++) {
            const int vil = (gs_int(x->ql, iqs + j) >> (4*i)) & 0x0F0F0F0F;
            const int vih = (((gs_int(x->qh, 8*half + iqs%8 + j) >> (2*(in/8))) >> (4*i)) << 4) & 0x30303030;
            const int u = gs_int(yb[2*i].qs, iqs%8 + j);
            sumi = gs_dp4a(vil | vih,  u, sumi);
            sumi = gs_dp4a(0xE0E0E0E0, u, sumi);
        }
        sumf = fmaf(GGML_CPU_FP16_TO_FP32(yb[2*i].d), (float) (sumi * scales[4*i]), sumf);
    }
    *ta = GGML_CPU_FP16_TO_FP32(x->d);
    *tb = sumf;
}

// type, K-block bytes, Q8_0 blocks per K-block, threads per K-block (qi/vdr), vdr, warps, fused add
void ggml_vec_dot_iq4_nl_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    gs_dot(n/QK4_NL, sizeof(block_iq4_nl), 1, 2, 2, 4, 1, gs_term_iq4_nl, vx, vy, s);
}
void ggml_vec_dot_iq3_xxs_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    gs_dot(n/QK_K, sizeof(block_iq3_xxs), 8, 8, 2, 4, 1, gs_term_iq3_xxs, vx, vy, s);
}
void ggml_vec_dot_iq2_s_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    gs_dot(n/QK_K, sizeof(block_iq2_s), 8, 8, 2, 4, 1, gs_term_iq2_s, vx, vy, s);
}
void ggml_vec_dot_iq3_s_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    gs_dot(n/QK_K, sizeof(block_iq3_s), 8, 8, 2, 4, 1, gs_term_iq3_s, vx, vy, s);
}

void ggml_vec_dot_mxfp4_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    gs_dot(n/QK_MXFP4, sizeof(block_mxfp4), 1, 2, 2, 4, 1, gs_term_mxfp4, vx, vy, s);
}
void ggml_vec_dot_iq4_xs_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    gs_dot(n/QK_K, sizeof(block_iq4_xs), 8, 8, 4, 4, 1, gs_term_iq4_xs, vx, vy, s);
}
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

// Q2_K, 8 slices of a super-block at once (lane c = slice c = CUDA thread chunk c): the integer sums with maddubs, the float chain of each slice in the lanes.
// The 128 running sums of the kernel are 16 vectors of 8: block b adds into vector b % 16.
static inline __m256i gs_slice4(__m256i m) {   // m: 8 sums of 4 products; slice s is lanes 2s and 2s+1 -> 4 int32
    const __m256i h = _mm256_hadd_epi32(m, m);
    return _mm256_permutevar8x32_epi32(h, _mm256_setr_epi32(0, 1, 4, 5, 0, 1, 4, 5));
}

static void gs_dot_q2_K_avx2(int nb, const block_q2_K * GGML_RESTRICT x, const block_q8_0 * GGML_RESTRICT y, float * GGML_RESTRICT s) {
    __m256 acc[16];
    for (int k = 0; k < 16; k++) acc[k] = _mm256_setzero_ps();
    const __m256i m3 = _mm256_set1_epi8(3), ones8 = _mm256_set1_epi8(1), ones16 = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; b++) {
        const block_q2_K * xb = x + b;
        const block_q8_0 * yb = y + (size_t) b*8;
        __m256i isd[4], ism[4];
        for (int h = 0; h < 2; h++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *) (xb->qs + 32*h));
            for (int i = 0; i < 4; i++) {
                const __m256i w  = _mm256_and_si256(_mm256_srli_epi16(q, 2*i), m3);
                const __m256i yv = _mm256_loadu_si256((const __m256i *) yb[4*h + i].qs);
                const __m256i d4 = gs_slice4(_mm256_madd_epi16(_mm256_maddubs_epi16(w,     yv), ones16));
                const __m256i m4 = gs_slice4(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, yv), ones16));
                if (h == 0) { isd[i] = d4; ism[i] = m4; }
                else        { isd[i] = _mm256_inserti128_si256(isd[i], _mm256_castsi256_si128(d4), 1); ism[i] = _mm256_inserti128_si256(ism[i], _mm256_castsi256_si128(m4), 1); }
            }
        }
        int32_t sdv[4][8], smv[4][8]; float d8v[4][8];
        for (int c = 0; c < 8; c++) {
            for (int i = 0; i < 4; i++) {
                const int sb = xb->scales[8*(c/4) + 4*(i/2) + (c%4)/2 + 2*(i%2)];
                sdv[i][c] = sb & 0xF; smv[i][c] = sb >> 4;
                d8v[i][c] = GGML_CPU_FP16_TO_FP32(yb[4*(c/4) + i].d);
            }
        }
        __m256 sumf_d = _mm256_setzero_ps(), sumf_m = _mm256_setzero_ps();
        for (int i = 0; i < 4; i++) {
            const __m256 d8 = _mm256_loadu_ps(d8v[i]);
            const __m256 xd = _mm256_cvtepi32_ps(_mm256_mullo_epi32(isd[i], _mm256_loadu_si256((const __m256i *) sdv[i])));
            const __m256 xm = _mm256_cvtepi32_ps(_mm256_mullo_epi32(ism[i], _mm256_loadu_si256((const __m256i *) smv[i])));
            sumf_d = _mm256_fmadd_ps(d8, xd, sumf_d);
            sumf_m = _mm256_fmadd_ps(d8, xm, sumf_m);
        }
        const __m256 dy_sm = _mm256_mul_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(xb->dmin)), sumf_m);
        const __m256 t = _mm256_fmsub_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(xb->d)), sumf_d, dy_sm);
        acc[b % 16] = _mm256_add_ps(acc[b % 16], t);
    }
    float tmp[4][32];
    for (int k = 0; k < 16; k++) _mm256_storeu_ps(&tmp[k/4][(k%4)*8], acc[k]);
    float lane[32];
    for (int l = 0; l < 32; l++) lane[l] = ((tmp[0][l] + tmp[1][l]) + tmp[2][l]) + tmp[3][l];
    *s = ggml_gpu_shape_reduce(lane);
}
#endif

void ggml_vec_dot_q2_K_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
#if defined(__AVX2__) && defined(__FMA__)
    gs_dot_q2_K_avx2(n/QK_K, vx, vy, s);
#else
    gs_dot(n/QK_K, sizeof(block_q2_K), 8, 8, 2, 4, 1, gs_term_q2_K, vx, vy, s);
#endif
}
void ggml_vec_dot_q3_K_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    gs_dot(n/QK_K, sizeof(block_q3_K), 8, 8, 2, 4, 1, gs_term_q3_K, vx, vy, s);
}
void ggml_vec_dot_q4_K_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    gs_dot(n/QK_K, sizeof(block_q4_K), 8, 16, 2, 4, 1, gs_term_q4_K, vx, vy, s);
}
void ggml_vec_dot_q5_K_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    gs_dot(n/QK_K, sizeof(block_q5_K), 8, 16, 2, 4, 1, gs_term_q5_K, vx, vy, s);
}
void ggml_vec_dot_q6_K_q8_0_gpu_shape(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy) {
    gs_dot(n/QK_K, sizeof(block_q6_K), 8, 16, 2, 4, 1, gs_term_q6_K, vx, vy, s);
}

// the dot product the switch puts in place of a type's own (as a ggml_vec_dot_t), or NULL: its activation is then always the Q8_0 row of quantize_row_q8_0_gpu_shape
#define GS_VEC_DOT(name, inner) \
    static void name(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) { \
        UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc); \
        inner(n, s, vx, vy); \
    }
GS_VEC_DOT(gs_vec_dot_q8_0,    ggml_vec_dot_q8_0_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_q2_0,    ggml_vec_dot_q2_0_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_iq4_nl,  ggml_vec_dot_iq4_nl_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_iq3_xxs, ggml_vec_dot_iq3_xxs_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_iq2_s,   ggml_vec_dot_iq2_s_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_iq3_s,   ggml_vec_dot_iq3_s_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_mxfp4,   ggml_vec_dot_mxfp4_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_iq4_xs,  ggml_vec_dot_iq4_xs_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_q2_K,    ggml_vec_dot_q2_K_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_q3_K,    ggml_vec_dot_q3_K_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_q4_K,    ggml_vec_dot_q4_K_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_q5_K,    ggml_vec_dot_q5_K_q8_0_gpu_shape)
GS_VEC_DOT(gs_vec_dot_q6_K,    ggml_vec_dot_q6_K_q8_0_gpu_shape)

void * ggml_cpu_gpu_shape_vec_dot(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:    return (void *) gs_vec_dot_q8_0;
        case GGML_TYPE_Q2_0:    return (void *) gs_vec_dot_q2_0;
        case GGML_TYPE_IQ4_NL:  return (void *) gs_vec_dot_iq4_nl;
        case GGML_TYPE_IQ3_XXS: return (void *) gs_vec_dot_iq3_xxs;
        case GGML_TYPE_IQ2_S:   return (void *) gs_vec_dot_iq2_s;
        case GGML_TYPE_IQ3_S:   return (void *) gs_vec_dot_iq3_s;
        case GGML_TYPE_MXFP4:   return (void *) gs_vec_dot_mxfp4;
        case GGML_TYPE_IQ4_XS:  return (void *) gs_vec_dot_iq4_xs;
        case GGML_TYPE_Q2_K:    return (void *) gs_vec_dot_q2_K;
        case GGML_TYPE_Q3_K:    return (void *) gs_vec_dot_q3_K;
        case GGML_TYPE_Q4_K:    return (void *) gs_vec_dot_q4_K;
        case GGML_TYPE_Q5_K:    return (void *) gs_vec_dot_q5_K;
        case GGML_TYPE_Q6_K:    return (void *) gs_vec_dot_q6_K;
        default:                return NULL;
    }
}

void ggml_vec_dot_q2_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    if (ggml_cpu_gpu_shape()) { ggml_vec_dot_q2_0_q8_0_gpu_shape(n, s, vx, vy); return; }
    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 2 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT qs = &x[i].qs[k * 8];
            const int8_t  * GGML_RESTRICT qy = yb->qs;

            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                // Extract 4 two-bit values, map {0,1,2,3} -> {-1,0,1,2}
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q4_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >>   4) - 8;

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d);
    }

    *s = sumf;
}

// TODO: add WASM SIMD
void ggml_vec_dot_q4_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >>   4);

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_mxfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_MXFP4;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_E8M0_TO_FP32_HALF(x[ib].e);

        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

// NVFP4: super-block of 64 elements = 4 sub-blocks of 16 = 2 q8_0 blocks
void ggml_vec_dot_nvfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_NVFP4;

    float sumf = 0;

    for (int ib = 0; ib < nb; ++ib) {
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = ggml_ue4m3_to_fp32(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off   = (s_idx % 2) * QK_NVFP4_SUB;
            const float dy = GGML_CPU_FP16_TO_FP32(y[2*ib + q8_block].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[s_idx*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8_block].qs[q8_off + j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += y[2*ib + q8_block].qs[q8_off + j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }

            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
    *s = sumf;
}

void ggml_vec_dot_f8_e4m3_f32_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const ggml_fp8_e4m3_t * GGML_RESTRICT x = vx;
    const float * GGML_RESTRICT y = vy;

    float sumf = 0.0f;
    int pos = 0;
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)
    GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
    const int np = n - n % GGML_F32_STEP;
    for (; pos < np; pos += GGML_F32_STEP) {
        for (int j = 0; j < GGML_F32_ARR; ++j) {
            const int offset = pos + j*GGML_F32_EPR;
            float values[GGML_F32_EPR];
            for (int k = 0; k < GGML_F32_EPR; ++k) {
                values[k] = ggml_table_f32_f8_e4m3[x[offset + k].bits];
            }
            const GGML_F32_VEC ax = GGML_F32_VEC_LOAD(values);
            sum[j] = GGML_F32_VEC_FMA(sum[j], ax, GGML_F32_VEC_LOAD(y + offset));
        }
    }
    GGML_F32_VEC_REDUCE(sumf, sum);
#endif
    for (; pos < n; ++pos) {
        sumf += ggml_table_f32_f8_e4m3[x[pos].bits] * y[pos];
    }
    *s = sumf;
}

void ggml_vec_dot_q5_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));

            const int32_t x0 = (int8_t)(((x[ib].qs[j] & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((x[ib].qs[j] >>   4) | xh_1) - 16);

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q5_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;

            const int32_t x0 = (x[ib].qs[j] & 0xF) | xh_0;
            const int32_t x1 = (x[ib].qs[j] >>  4) | xh_1;

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_q8_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    if (ggml_cpu_gpu_shape()) { ggml_vec_dot_q8_0_q8_0_gpu_shape(n, s, vx, vy); return; }
    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

// PTQ1_0 x Q8_0. The trits are stored base-3 interleaved rather than in element
// order, so decode a block into element order first using the same traversal as
// dequantize_row_ptq1_0, so the two stay in step. Four Q8_0 blocks
// cover one 128-wide PTQ1_0 block.
void ggml_vec_dot_ptq1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK_PTQ1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_ptq1_0 * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    static const size_t  stages[3] = {32, 16, 8};

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        int8_t q[QK_PTQ1_0];
        int o = 0;

        size_t j = 0;
        for (size_t st = 0; st < 3; ++st) {
            const size_t c = stages[st];
            for (; j + c <= sizeof(x->qs); j += c) {
                for (size_t nn = 0; nn < 5; ++nn) {
                    for (size_t m = 0; m < c; ++m) {
                        const uint8_t v  = x[i].qs[j + m] * pow3[nn];
                        const int16_t xi = ((uint16_t) v * 3) >> 8;
                        q[o++] = (int8_t) (xi - 1);
                    }
                }
            }
        }
        for (size_t nn = 0; nn < 4; ++nn) {
            for (size_t h = 0; h < sizeof(x->qh); ++h) {
                const uint8_t v  = x[i].qh[h] * pow3[nn];
                const int16_t xi = ((uint16_t) v * 3) >> 8;
                q[o++] = (int8_t) (xi - 1);
            }
        }
        assert(o == QK_PTQ1_0);

        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);
        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;
            for (int b = 0; b < 32; ++b) {
                sumi_block += (int) q[k*32 + b] * (int) yb->qs[b];
            }
            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_tq1_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int sum = 0;

        for (size_t j = 0; j < sizeof(x->qs) - sizeof(x->qs) % 32; j += 32) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*32 + m];
                }
            }
        }
        for (size_t j = sizeof(x->qs) - sizeof(x->qs) % 32; j < sizeof(x->qs); j += 16) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 16; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*16 + m];
                }
            }
        }

        for (size_t l = 0; l < 4; ++l) {
            for (size_t j = 0; j < sizeof(x->qh); ++j) {
                uint8_t q = x[i].qh[j] * pow3[l];
                uint16_t xi = ((uint16_t) q * 3) >> 8;
                sum += (xi - 1) * y[i].qs[sizeof(x->qs)*5 + l*sizeof(x->qh) + j];
            }
        }

        sumf += (float) sum * (GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d);
    }

    *s = sumf;
}

void ggml_vec_dot_tq2_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq2_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int32_t sumi = 0;

        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t k = 0; k < 32; ++k) {
                    sumi += y[i].qs[j*4 + l*32 + k] * (((x[i].qs[j + k] >> (l*2)) & 3) - 1);
                }
            }
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        sumf += (float) sumi * d;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const uint8_t * q2 = x[i].qs;
        const  int8_t * q8 = y[i].qs;
        const uint8_t * sc = x[i].scales;

        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        const float dall = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        int isum = 0;
        int is = 0;
        int d;
        for (int k = 0; k < QK_K/128; ++k) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                d = sc[is++] & 0xF;
                int isuml = 0;
                for (int l =  0; l < 16; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                d = sc[is++] & 0xF;
                isuml = 0;
                for (int l = 16; l < 32; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf += dall * isum - dmin * summs;
    }
    *s = sumf;
}

void ggml_vec_dot_q3_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    // scalar version
    // This function is written like this so the compiler can manage to vectorize most of it
    // Using -Ofast, GCC and clang manage to produce code that is within a factor of 2 or so from the
    // manually vectorized version above. Every other version I tried would run at least 4 times slower.
    // The ideal situation would be if we could just write the code once, and the compiler would
    // automatically produce the best possible set of machine instructions, instead of us having to manually
    // write vectorized versions for AVX, ARM_NEON, etc.

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    uint32_t auxs[4];
    const int8_t * scales = (const int8_t*)auxs;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].hmask;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) a[l] = q3[l] & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 2) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 4) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 6) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            q3 += 32;
        }
        a = aux8;

        memcpy(auxs, x[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int j = 0; j < QK_K/16; ++j) {
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q4_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            a += 32;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            a += 32; q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q5_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q6_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a  += 128;
            q4 += 64;
            qh += 32;
        }
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/16; ++j) {
            int scale = x[i].scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_iq2_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, q2, 2*sizeof(uint32_t));
            q2 += 4;
            const uint32_t ls = 2*(aux32[1] >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const uint8_t  * GGML_RESTRICT sc = x[i].scales;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint16_t ls1 = 2*(sc[ib32] & 0xf) + 1;
            const uint16_t ls2 = 2*(sc[ib32] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls2;
            q2 += 4;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const int8_t  * q8 = y[i].qs;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = qs + QK_K/8;

        int bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            int ls1 = 1 + 2*(x[i].scales[ib32] & 0xf);
            int ls2 = 1 + 2*(x[i].scales[ib32] >>  4);
            int sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi1 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi2 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qs += 4;
            signs += 4;
        }

        sumf += d * bsum;
    }

    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq3_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(&aux32, gas, sizeof(uint32_t)); gas += sizeof(uint32_t);
            const uint32_t ls = 2*(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*l+0]);
                const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*l+1]);
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            q3 += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.25f * sumf;
}

void ggml_vec_dot_iq3_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint8_t * GGML_RESTRICT signs = x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const uint32_t ls1 = 2*(x[i].scales[ib32/2] & 0xf) + 1;
            const uint32_t ls2 = 2*(x[i].scales[ib32/2] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+0] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+1] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls2;
        }
        sumf += d * bsum;
    }
    *s = sumf;
}

void ggml_vec_dot_iq1_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = 2*((qh[ib] >> 12) & 7) + 1;
            const int delta = qh[ib] & 0x8000 ? -1 : 1;
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh[ib] >> 3*l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) {
                    lsum += q8[j] * grid[j];
                }
                q8 += 8;
            }
            sumi  += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]);
            qs += 4;
        }

        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d * (sumi + IQ1S_DELTA * sumi1);
    }

    *s = sumf;
}

void ggml_vec_dot_iq1_m_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_m * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    iq1m_scale_t scale;

    int sum1[2], sum2[2], delta[4];

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            delta[0] = qh[0] & 0x08 ? -1 : 1;
            delta[1] = qh[0] & 0x80 ? -1 : 1;
            delta[2] = qh[1] & 0x08 ? -1 : 1;
            delta[3] = qh[1] & 0x80 ? -1 : 1;
            sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((uint16_t)qh[l/2] << (8 - 4*(l%2))) & 0x700)));
                int lsum1 = 0, lsum2 = 0;
                for (int j = 0; j < 8; ++j) {
                    lsum1 += q8[j] * grid[j];
                    lsum2 += q8[j];
                }
                q8 += 8;
                sum1[l/2] += lsum1;
                sum2[l/2] += lsum2*delta[l];
            }

            const int ls1 = 2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1;
            const int ls2 = 2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1;

            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
            qs += 4;
            qh += 2;
        }

        sumf += GGML_CPU_FP16_TO_FP32(scale.f16) * y[i].d * (sumi1 + IQ1M_DELTA * sumi2);
    }

    *s = sumf;
}

void ggml_vec_dot_iq4_nl_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void ggml_vec_dot_iq4_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d4d8 = GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d;
        uint16_t h = x[ibl].scales_h;
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint8_t ls1 = (x[ibl].scales_l[ib/2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (x[ibl].scales_l[ib/2] >>  4) | ((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d4d8*(ls1 - 32);
            const float d2 = d4d8*(ls2 - 32);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d1 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
            sumi1 = sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d2 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
        }
    }
    *s = sumf;
}

// ============================ 4-bit non-linear quants

void quantize_row_iq4_nl(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK4_NL == 0);
    quantize_row_iq4_nl_ref(x, y, k);
}

void quantize_row_iq4_xs(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq4_xs(x, y, 1, k, NULL);
}
