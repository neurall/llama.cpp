// fork: the bell pool's AVX-512 dot kernels (llama-iq4-avx512-fork.h: IQ4_XS), built with AVX-512 F, BW, VL and VNNI whatever the rest of libllama
// is built for (src/CMakeLists.txt gives this file its own flags). llama_bell_dots512_fork hands them out only on a CPU that has them and an OS
// that saves the ZMM registers. The engine times each on real rows against the kernel it would run otherwise (bell_dot1_pick, bell_dot2_pick).
#include "llama-iq4-avx512-fork.h"

#include "ggml.h"

#include <cstddef>

extern "C" {
typedef void (*llama_bell_dot_fn)(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
typedef void (*llama_bell_dot2_fn)(int n, float * s_a, float * s_b, const void * vxa, const void * vxb, const void * vy);
// as llama_bell_dots_fork (llama-belldots-avx2-fork.cpp): the AVX-512 kernels for weight type `type`; false: none for this type or this CPU
bool llama_bell_dots512_fork(int type, int * act, llama_bell_dot_fn * dot, llama_bell_dot2_fn * dot2);
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>

// cpuid itself, as llama-belldots-avx2-fork.cpp (the Windows release link has no __cpu_model)
static bool bell_cpu_avx512_vnni() {
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) {
        return false;
    }
    if (!((c >> 12) & 1) || !((c >> 27) & 1) || !((c >> 28) & 1) || !((c >> 29) & 1)) {   // FMA, OSXSAVE, AVX, F16C
        return false;
    }
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 0xE6) != 0xE6) {   // the OS saves XMM, YMM, the mask registers and both ZMM parts
        return false;
    }
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        return false;
    }
    return ((b >> 5) & 1) && ((b >> 16) & 1) && ((b >> 30) & 1) && ((b >> 31) & 1) && ((c >> 11) & 1);   // AVX2, AVX-512 F, BW, VL, VNNI
}

static void d_iq4_xs(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) { llama_dot_iq4_xs_q8_K_avx512(n, s, bs, vx, bx, vy, by, nrc); }
static void d2_iq4_xs(int n, float * s_a, float * s_b, const void * vxa, const void * vxb, const void * vy) { llama_dot2_iq4_xs_q8_K_avx512(n, s_a, s_b, vxa, vxb, vy); }

bool llama_bell_dots512_fork(int type, int * act, llama_bell_dot_fn * dot, llama_bell_dot2_fn * dot2) {
    static const bool cpu = bell_cpu_avx512_vnni();
    *dot = nullptr; *dot2 = nullptr;
    if (!cpu) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_IQ4_XS: *act = GGML_TYPE_Q8_K; *dot = d_iq4_xs; *dot2 = d2_iq4_xs; return true;
        default:               return false;
    }
}
#else
// no AVX-512 flags for this file (another architecture, or a compiler without the GCC/clang builtins): no kernel
bool llama_bell_dots512_fork(int, int *, llama_bell_dot_fn * dot, llama_bell_dot2_fn * dot2) {
    *dot = nullptr; *dot2 = nullptr;
    return false;
}
#endif
