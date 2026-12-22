// fork: the bell pool's own dot kernels (llama-iq2s-, -iq2x-, -iq3-, -iq4-, -kq-, -iq1-avx2-fork.h) built with AVX2, FMA and F16C whatever the rest of
// libllama is built for (src/CMakeLists.txt gives this file its own flags). llama_bell_dots_fork hands them out only on a CPU that has all three.
// Each is bit-identical to the AVX2 form of the CPU backend's vec_dot for its type (tests/test-*-avx2-fork.cpp). One thread, cold weights, Zen 2,
// against the backend's own dot (2026-11-19): IQ3_XXS +46%, IQ3_S +44%, IQ2_XXS +47%, IQ2_XS +57%, Q2_K +11%, Q3_K +18%, Q4_K +16%, IQ4_XS +6%;
// two rows in one pass: IQ4_NL +9 to 19%, Q2_0 +19 to 23%, MXFP4 +8 to 20% (their single rows only match the backend's, so those stay the backend's).
// IQ1_S and IQ1_M: 25 to 35 times the backend's default form on Zen 1 / Zen 2 (it builds its grid indices with pdep, microcoded there), 1.5 times its
// form without pdep. Q8_0 has no kernel here (a pair was 5% slower than the backend's two rows).
#include "llama-iq2s-avx2-fork.h"
#include "llama-iq2x-avx2-fork.h"
#include "llama-iq3-avx2-fork.h"
#include "llama-iq4-avx2-fork.h"
#include "llama-kq-avx2-fork.h"
#include "llama-iq1-avx2-fork.h"
#include "../ggml/src/ggml-cpu/lut-matvec-fork.h"

#include "ggml.h"

#include <cstddef>
#include <cstdlib>
#include <cstring>

extern "C" {
typedef void (*llama_bell_dot_fn)(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
typedef void (*llama_bell_dot2_fn)(int n, float * s_a, float * s_b, const void * vxa, const void * vxb, const void * vy);
// the kernels for weight type `type` against activation type *act (the one the caller must have quantized to). *dot: one row (nullptr: the backend's
// stays), *dot2: two rows against one activation row (nullptr: none). false: nothing for this type or this CPU
bool llama_bell_dots_fork(int type, int * act, llama_bell_dot_fn * dot, llama_bell_dot2_fn * dot2);
// the lookup-table rows for weight type `type` against Q8_K activations (ggml/src/ggml-cpu/lut-matvec-fork.h). repack: 32 weight rows of row_blocks
// blocks each -> row_blocks * w_block bytes; tables: the tables of blocks [b0, b1) of a quantized input, tab_block bytes per block; dot32: 32 repacked
// rows against the input and its tables. false: nothing for this type or this CPU
struct llama_bell_lut {
    void (*repack)(const void * rows, int row_blocks, void * out);
    void (*tables)(const void * q, int b0, int b1, uint8_t * tab);
    void (*dot32)(const void * w, int nb, const void * q, const uint8_t * tab, float * out);
    size_t tab_block, w_block;
    int rows;   // rows per dot32 call (32 to 512)
    int unit;   // rows a repack call takes: 0 = 32; the AVX-512 copy takes 64 (w_block stays the bytes of 32 rows)
};
bool llama_bell_lut_fork(int type, struct llama_bell_lut * lut);
bool llama_bell_lut512_fork(int type, int z, struct llama_bell_lut * lut);   // llama-belllut-avx512-fork.cpp: variants 9, 10, 11
// the same with dot32 and rows of variant v (lut_var_rows, lut_var_pf: 0..5 = 32 / 64 / 128 rows a call x prefetch off / on; the copy and the tables are
// the same for every variant); v < 0: the starting value above
bool llama_bell_lut_var_fork(int type, int v, struct llama_bell_lut * lut);
}

#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <cstdlib>
#include <initializer_list>

// cpuid itself: __builtin_cpu_supports needs compiler-rt's __cpu_model, which the Windows release link (clang, -nostdlib) does not bring
static bool bell_cpu_avx2_fma_f16c() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) {
        return false;
    }
    if (!((c >> 12) & 1) || !((c >> 27) & 1) || !((c >> 28) & 1) || !((c >> 29) & 1)) {   // FMA, OSXSAVE, AVX, F16C
        return false;
    }
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 6) != 6) {   // the OS saves the YMM registers
        return false;
    }
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((b >> 5) & 1);   // AVX2
}

#define BELL_DOT(name, fn)  static void name(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) { fn(n, s, bs, vx, bx, vy, by, nrc); }
#define BELL_DOT2(name, fn) static void name(int n, float * s_a, float * s_b, const void * vxa, const void * vxb, const void * vy) { fn(n, s_a, s_b, vxa, vxb, vy); }
BELL_DOT (d_iq2_s,    llama_dot_iq2_s_q8_K_avx2)    BELL_DOT2(d2_iq2_s,   llama_dot2_iq2_s_q8_K_avx2)
BELL_DOT (d_iq2_xxs,  llama_dot_iq2_xxs_q8_K_avx2)  BELL_DOT2(d2_iq2_xxs, llama_dot2_iq2_xxs_q8_K_avx2)
BELL_DOT (d_iq2_xs,   llama_dot_iq2_xs_q8_K_avx2)   BELL_DOT2(d2_iq2_xs,  llama_dot2_iq2_xs_q8_K_avx2)
BELL_DOT (d_iq3_xxs,  llama_dot_iq3_xxs_q8_K_avx2)  BELL_DOT2(d2_iq3_xxs, llama_dot2_iq3_xxs_q8_K_avx2)
BELL_DOT (d_iq3_s,    llama_dot_iq3_s_q8_K_avx2)    BELL_DOT2(d2_iq3_s,   llama_dot2_iq3_s_q8_K_avx2)
BELL_DOT (d_iq1_s,    llama_dot_iq1_s_q8_K_avx2)    BELL_DOT2(d2_iq1_s,   llama_dot2_iq1_s_q8_K_avx2)
BELL_DOT (d_iq1_m,    llama_dot_iq1_m_q8_K_avx2)    BELL_DOT2(d2_iq1_m,   llama_dot2_iq1_m_q8_K_avx2)
BELL_DOT (d_iq4_xs,   llama_dot_iq4_xs_q8_K_avx2)   BELL_DOT2(d2_iq4_xs,  llama_dot2_iq4_xs_q8_K_avx2)
BELL_DOT (d_q2_K,     llama_dot_q2_K_q8_K_avx2)
BELL_DOT (d_q3_K,     llama_dot_q3_K_q8_K_avx2)
BELL_DOT (d_q4_K,     llama_dot_q4_K_q8_K_avx2)
BELL_DOT2(d2_iq4_nl,  llama_dot2_iq4_nl_q8_0_avx2)
BELL_DOT2(d2_mxfp4,   llama_dot2_mxfp4_q8_0_avx2)
BELL_DOT2(d2_q2_0,    llama_dot2_q2_0_q8_0_avx2)

static void lut1_repack_v(const void * rows, int row_blocks, void * out) { lut1_repack((const block_iq1_s *) rows, row_blocks, (lut1_block *) out); }
static void lut1_repack_fast_v(const void * rows, int row_blocks, void * out) { lut1_repack_fast((const block_iq1_s *) rows, row_blocks, (lut1_block *) out); }
// tile: the "copy" is the weight rows themselves (the pool passes the weights; only the tests copy), repacked at each call (lut1_tile_dot)
static void lut1_tile_rows_v(const void * rows, int row_blocks, void * out) { memcpy(out, rows, (size_t) 32 * row_blocks * sizeof(block_iq1_s)); }
template <int NT> static void lut1_tile_v(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lut1_tile_dot<NT>((const lut1_raw *) w, nb, (const block_q8_K *) q, tab, out); }
// the table repack (lut1_repack_fast: the same bytes, 2189 -> 237 us per 1024 x 2048 matrix on Zen 2); LLAMA_BELL_REPACK=old: the compare one
static bool bell_repack_old() { static const bool o = getenv("LLAMA_BELL_REPACK") && !strcmp(getenv("LLAMA_BELL_REPACK"), "old"); return o; }
static void lut1_tables_v(const void * q, int b0, int b1, uint8_t * tab) { lut1_tables((const block_q8_K *) q, b0, b1, tab); }
static void lut1_dot32_v(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lut1_dot32((const lut1_block *) w, nb, (const block_q8_K *) q, tab, out); }

static void lut3_repack_v(const void * rows, int row_blocks, void * out) { lut3_repack((const block_iq3_s *) rows, row_blocks, (lut3_block *) out); }
static void lut3_tables_v(const void * q, int b0, int b1, uint8_t * tab) { lut3_tables((const block_q8_K *) q, b0, b1, tab); }
// 64 rows a call: the six tables of two weights are loaded once for both batches (640 x 2560, one thread: 55.0 us against 62.9 for 32 rows a call)
static void lut3_dot64_v(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lut3_dot<2, false>((const lut3_block *) w, nb, (const block_q8_K *) q, tab, out); }

static void lut1m_repack_v(const void * rows, int row_blocks, void * out) { lut1m_repack((const block_iq1_m *) rows, row_blocks, (lut1m_block *) out); }
static void lut1m_tables_v(const void * q, int b0, int b1, uint8_t * tab) { lut1m_tables((const block_q8_K *) q, b0, b1, tab); }
// 32 rows a call with prefetch (640 x 2560, one thread: 38.1 us against 103.6 for the pool dot, 43.4 for 64 rows a call)
static void lut1m_dot32_v(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lut1m_dot<1, true>((const lut1m_block *) w, nb, (const block_q8_K *) q, tab, out); }

typedef void (*bell_lut_dot_fn)(const void * w, int nb, const void * q, const uint8_t * tab, float * out);
#define BELL_LUT_VARS(name, fn, BLK, ...) \
    template <int NT, bool PF> static void name##_var(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { fn<NT, PF __VA_OPT__(,) __VA_ARGS__>((const BLK *) w, nb, (const block_q8_K *) q, tab, out); } \
    static const bell_lut_dot_fn name##_vars[LUT_N_VAR] = { name##_var<1, false>, name##_var<1, true>, name##_var<2, false>, name##_var<2, true>, name##_var<4, false>, name##_var<4, true> };
BELL_LUT_VARS(lut1,  lut1_dot,  lut1_block, false)
BELL_LUT_VARS(lut3,  lut3_dot,  lut3_block)
BELL_LUT_VARS(lut1m, lut1m_dot, lut1m_block)

// L1 data cache of this core in bytes: cpuid leaf 4 (Intel) or 0x8000001D (AMD), sub-leaf 0; 32 KiB when neither answers
static size_t bell_l1d_bytes() {
    for (unsigned leaf : { 4u, 0x8000001Du }) {
        unsigned a, b, c, d;
        if (__get_cpuid_count(leaf, 0, &a, &b, &c, &d) && (a & 31) == 1) {   // type 1: a data cache
            return (size_t) ((b >> 22) + 1) * (((b >> 12) & 0x3FF) + 1) * ((b & 0xFFF) + 1) * ((size_t) c + 1);
        }
    }
    return 32768;
}
// batches of 32 rows a call for a codebook kernel on this CPU (lut_pick_nt); LLAMA_BELL_LUT_NT=1|2|4 fixes it for a sweep
static int bell_lut_nt(size_t tab_block, size_t w_block) {
    static const size_t l1d = bell_l1d_bytes();
    const char * e = getenv("LLAMA_BELL_LUT_NT");
    const int f = e ? atoi(e) : 0;
    return f == 1 || f == 2 || f == 4 ? f : lut_pick_nt(l1d, tab_block, w_block, 4);
}

// a codebook type: config C and PF (prefetch of the next block's codes) as timed (kernel-gains.md); the rows a call come from the L1 data cache size
#define BELL_LUTC(name, BLK, PF, rp, ...) \
    static void name##_repack(const void * rows, int row_blocks, void * out) { rp<__VA_ARGS__>((const BLK *) rows, row_blocks, (lutc_block<__VA_ARGS__> *) out); } \
    static void name##_tables(const void * q, int b0, int b1, uint8_t * tab) { lutc_tables<__VA_ARGS__>((const block_q8_K *) q, b0, b1, tab); } \
    static void name##_dot1(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lutc_dot<__VA_ARGS__, 1, PF>((const lutc_block<__VA_ARGS__> *) w, nb, (const block_q8_K *) q, tab, out); } \
    static void name##_dot2(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lutc_dot<__VA_ARGS__, 2, PF>((const lutc_block<__VA_ARGS__> *) w, nb, (const block_q8_K *) q, tab, out); } \
    static void name##_dot4(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lutc_dot<__VA_ARGS__, 4, PF>((const lutc_block<__VA_ARGS__> *) w, nb, (const block_q8_K *) q, tab, out); } \
    template <int NT, bool PF2> static void name##_var(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lutc_dot<__VA_ARGS__, NT, PF2>((const lutc_block<__VA_ARGS__> *) w, nb, (const block_q8_K *) q, tab, out); } \
    static const bell_lut_dot_fn name##_vars[LUT_N_VAR] = { name##_var<1, false>, name##_var<1, true>, name##_var<2, false>, name##_var<2, true>, name##_var<4, false>, name##_var<4, true> }; \
    static llama_bell_lut name() { \
        const int nt = bell_lut_nt(lutc_tab_bytes<__VA_ARGS__>, sizeof(lutc_block<__VA_ARGS__>)); \
        return { name##_repack, name##_tables, nt == 4 ? name##_dot4 : nt == 2 ? name##_dot2 : name##_dot1, lutc_tab_bytes<__VA_ARGS__>, sizeof(lutc_block<__VA_ARGS__>), 32 * nt }; \
    }
// Q3_K: two-part products, 64 rows a call (640 x 2560, one thread: 52.3 us against 62.4 for the pool dot, 53.9 for 32 rows a call)
BELL_LUTC(lutc_pick_q3_K, block_q3_K, false, lutc_repack_q3_K, lutc_q3k<5, 2, 8, 8, false>)
// IQ3_XXS: three 4-bit parts, 64 rows a call, prefetch (640 x 2560, one thread: 65.9 us against 145.5 for the pool dot)
BELL_LUTC(lutc_pick_iq3_xxs, block_iq3_xxs, true, lutc_repack_iq3_xxs, lutc_iq3xxs<4, 3, 16, 8, false>)
// IQ2_XXS: 5-bit parts, 64 rows a call, prefetch (640 x 2560, one thread: 71.3 us against 91.6 for the pool dot)
BELL_LUTC(lutc_pick_iq2_xxs, block_iq2_xxs, true, lutc_repack_iq2_xxs, lutc_iq2<8, 5, 3, 8, 16, false>)
// IQ2_XS: 5-bit parts, 32 rows a call (640 x 2560, one thread: 72.5 us against 99.4 for the pool dot)
BELL_LUTC(lutc_pick_iq2_xs, block_iq2_xs, false, lutc_repack_iq2_xs, lutc_iq2<16, 5, 3, 8, 16, false>)
// IQ2_S: 5-bit parts, 32 rows a call (640 x 2560, one thread: 73.7 us against 100.2 for the pool dot)
BELL_LUTC(lutc_pick_iq2_s, block_iq2_s, false, lutc_repack_iq2_s, lutc_iq2<16, 5, 3, 8, 16, false>)
//LUTC_PICKS

bool llama_bell_lut_fork(int type, struct llama_bell_lut * lut) {
    static const bool cpu = bell_cpu_avx2_fma_f16c();
    if (!cpu) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_IQ1_S: *lut = { bell_repack_old() ? lut1_repack_v : lut1_repack_fast_v, lut1_tables_v, lut1_dot32_v, 32 * 64, sizeof(lut1_block), 32 }; return true;
        case GGML_TYPE_IQ3_S: *lut = { lut3_repack_v, lut3_tables_v, lut3_dot64_v, 48 * 256, sizeof(lut3_block), 64 }; return true;
        case GGML_TYPE_Q3_K:  *lut = lutc_pick_q3_K(); return true;
        case GGML_TYPE_IQ3_XXS: *lut = lutc_pick_iq3_xxs(); return true;
        case GGML_TYPE_IQ2_XXS: *lut = lutc_pick_iq2_xxs(); return true;
        case GGML_TYPE_IQ2_XS: *lut = lutc_pick_iq2_xs(); return true;
        case GGML_TYPE_IQ2_S: *lut = lutc_pick_iq2_s(); return true;
        case GGML_TYPE_IQ1_M: *lut = { lut1m_repack_v, lut1m_tables_v, lut1m_dot32_v, lut1m_tab_bytes, sizeof(lut1m_block), 32 }; return true;
        default:              return false;
    }
}

bool llama_bell_lut_var_fork(int type, int v, struct llama_bell_lut * lut) {
    if (!llama_bell_lut_fork(type, lut)) { return false; }
    if (v < 0 || v >= LUT_N_VAR) { return true; }
    if (lut_var_z(v)) { return llama_bell_lut512_fork(type, v - 9, lut); }   // AVX-512: its own copy, tables and kernel
    if (lut_var_tile(v)) {   // IQ1_S only so far
        static const bell_lut_dot_fn tile[3] = { lut1_tile_v<1>, lut1_tile_v<2>, lut1_tile_v<4> };
        if (type != GGML_TYPE_IQ1_S) { return false; }
        lut->repack = lut1_tile_rows_v; lut->dot32 = tile[v - 6]; lut->w_block = 32 * sizeof(block_iq1_s); lut->rows = lut_var_rows(v);
        return true;
    }
    const bell_lut_dot_fn * vars = nullptr;
    switch (type) {
        case GGML_TYPE_IQ1_S:   vars = lut1_vars; break;
        case GGML_TYPE_IQ3_S:   vars = lut3_vars; break;
        case GGML_TYPE_IQ1_M:   vars = lut1m_vars; break;
        case GGML_TYPE_Q3_K:    vars = lutc_pick_q3_K_vars; break;
        case GGML_TYPE_IQ3_XXS: vars = lutc_pick_iq3_xxs_vars; break;
        case GGML_TYPE_IQ2_XXS: vars = lutc_pick_iq2_xxs_vars; break;
        case GGML_TYPE_IQ2_XS:  vars = lutc_pick_iq2_xs_vars; break;
        case GGML_TYPE_IQ2_S:   vars = lutc_pick_iq2_s_vars; break;
        default: return false;
    }
    lut->dot32 = vars[v]; lut->rows = lut_var_rows(v);
    return true;
}

bool llama_bell_dots_fork(int type, int * act, llama_bell_dot_fn * dot, llama_bell_dot2_fn * dot2) {
    static const bool cpu = bell_cpu_avx2_fma_f16c();
    *dot = nullptr; *dot2 = nullptr;
    if (!cpu) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_IQ2_S:   *act = GGML_TYPE_Q8_K; *dot = d_iq2_s;   *dot2 = d2_iq2_s;   return true;
        case GGML_TYPE_IQ2_XXS: *act = GGML_TYPE_Q8_K; *dot = d_iq2_xxs; *dot2 = d2_iq2_xxs; return true;
        case GGML_TYPE_IQ2_XS:  *act = GGML_TYPE_Q8_K; *dot = d_iq2_xs;  *dot2 = d2_iq2_xs;  return true;
        case GGML_TYPE_IQ3_XXS: *act = GGML_TYPE_Q8_K; *dot = d_iq3_xxs; *dot2 = d2_iq3_xxs; return true;
        case GGML_TYPE_IQ3_S:   *act = GGML_TYPE_Q8_K; *dot = d_iq3_s;   *dot2 = d2_iq3_s;   return true;
        case GGML_TYPE_IQ1_S:   *act = GGML_TYPE_Q8_K; *dot = d_iq1_s;   *dot2 = d2_iq1_s;   return true;
        case GGML_TYPE_IQ1_M:   *act = GGML_TYPE_Q8_K; *dot = d_iq1_m;   *dot2 = d2_iq1_m;   return true;
        case GGML_TYPE_IQ4_XS:  *act = GGML_TYPE_Q8_K; *dot = d_iq4_xs;  *dot2 = d2_iq4_xs;  return true;
        case GGML_TYPE_Q2_K:    *act = GGML_TYPE_Q8_K; *dot = d_q2_K;    return true;   // a pair gains nothing over two rows (Q2_K, Q3_K, Q4_K)
        case GGML_TYPE_Q3_K:    *act = GGML_TYPE_Q8_K; *dot = d_q3_K;    return true;
        case GGML_TYPE_Q4_K:    *act = GGML_TYPE_Q8_K; *dot = d_q4_K;    return true;
        case GGML_TYPE_IQ4_NL:  *act = GGML_TYPE_Q8_0; *dot2 = d2_iq4_nl; return true;
        case GGML_TYPE_MXFP4:   *act = GGML_TYPE_Q8_0; *dot2 = d2_mxfp4;  return true;
        case GGML_TYPE_Q2_0:    *act = GGML_TYPE_Q8_0; *dot2 = d2_q2_0;   return true;
        default:                return false;
    }
}
#else
// shortcut: no CPU check without the GCC/clang builtin (MSVC): the CPU backend's own dots stay; add a cpuid call when a Windows build shows the phase
bool llama_bell_dots_fork(int, int *, llama_bell_dot_fn * dot, llama_bell_dot2_fn * dot2) {
    *dot = nullptr; *dot2 = nullptr;
    return false;
}
bool llama_bell_lut_fork(int, struct llama_bell_lut *) { return false; }
bool llama_bell_lut_var_fork(int, int, struct llama_bell_lut *) { return false; }
#endif
