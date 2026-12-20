// fork: the lookup-table rows on AVX-512 (ggml/src/ggml-cpu/lut-matvec512-fork.h: IQ1_S), built with AVX-512 F, BW, VL, VBMI and VNNI whatever the
// rest of libllama is built for (src/CMakeLists.txt gives this file its own flags). llama_bell_lut512_fork hands them out only on a CPU that has
// them and an OS that saves the ZMM registers; the kernel pick times each against the AVX2 tables and the dots on the machine (variants z2, z4, z8).
// LLAMA_BELL_LUT_Z=0: none (the A/B switch).
#include "../ggml/src/ggml-cpu/lut-matvec512-fork.h"

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

extern "C" {
struct llama_bell_lut {   // as llama-belldots-avx2-fork.cpp
    void (*repack)(const void * rows, int row_blocks, void * out);
    void (*tables)(const void * q, int b0, int b1, uint8_t * tab);
    void (*dot32)(const void * w, int nb, const void * q, const uint8_t * tab, float * out);
    size_t tab_block, w_block;
    int rows;
    int unit;
};
// the AVX-512 kernel z (0, 1, 2: 128, 256, 512 rows a call) for weight type `type`, with its own repack (64 rows a call) and tables; false: none for
// this type or this CPU
bool llama_bell_lut512_fork(int type, int z, struct llama_bell_lut * lut);
}

#if defined(LUT_MATVEC512) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>

// cpuid itself, as llama-belldots-avx512-fork.cpp (the Windows release link has no __cpu_model)
static bool bell_cpu_avx512_vbmi_vnni() {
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
    return ((b >> 5) & 1) && ((b >> 16) & 1) && ((b >> 30) & 1) && ((b >> 31) & 1) && ((c >> 1) & 1) && ((c >> 11) & 1);   // AVX2, AVX-512 F, BW, VL, VBMI, VNNI
}

static void z1_repack_v(const void * rows, int row_blocks, void * out) { lutz1_repack((const block_iq1_s *) rows, row_blocks, (lutz1_block *) out); }
static void z1_tables_v(const void * q, int b0, int b1, uint8_t * tab) { lutz1_tables((const block_q8_K *) q, b0, b1, tab); }
template <int NT> static void z1_dot_v(const void * w, int nb, const void * q, const uint8_t * tab, float * out) { lutz1_dot<NT>((const lutz1_block *) w, nb, (const block_q8_K *) q, tab, out); }

bool llama_bell_lut512_fork(int type, int z, struct llama_bell_lut * lut) {
    static const bool cpu = bell_cpu_avx512_vbmi_vnni() && (!getenv("LLAMA_BELL_LUT_Z") || atoi(getenv("LLAMA_BELL_LUT_Z")) != 0);
    if (!cpu || z < 0 || z > 2) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_IQ1_S: {
            static void (* const dot[3])(const void *, int, const void *, const uint8_t *, float *) = { z1_dot_v<2>, z1_dot_v<4>, z1_dot_v<8> };
            // w_block: the bytes of 32 rows (the callers' unit): half a lutz1_block; the repack takes 64 rows a call
            *lut = { z1_repack_v, z1_tables_v, dot[z], lutz1_tab_bytes, sizeof(lutz1_block) / 2, 128 << z, 64 };
            return true;
        }
        default: return false;
    }
}
#else
// no AVX-512 flags for this file (another architecture, or a compiler without the GCC/clang builtins): no kernel
bool llama_bell_lut512_fork(int, int, struct llama_bell_lut *) { return false; }
#endif
