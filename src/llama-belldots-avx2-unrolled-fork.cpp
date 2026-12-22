// fork: the bell pool's IQ2 and IQ3 dots once more with the loop over a block's four pairs unrolled: one source, two builds. Which is quicker depends on
// the type and the CPU (Zen 2, two rows a call, 64 threads: IQ2_XXS -7 %, IQ2_S -10 %, IQ3_S -14 % cycles unrolled, IQ3_XXS +6 %), so the start's race
// (bell_dot1_pick, bell_dot2_pick) takes the quicker one on each machine.
#define LLAMA_BELL_UNROLL 1
#include "llama-iq2s-avx2-fork.h"
#include "llama-iq2x-avx2-fork.h"
#include "llama-iq3-avx2-fork.h"

#include "ggml.h"

extern "C" {
typedef void (*llama_bell_dot_fn)(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
typedef void (*llama_bell_dot2_fn)(int n, float * s_a, float * s_b, const void * vxa, const void * vxb, const void * vy);
bool llama_bell_dots_fork(int type, int * act, llama_bell_dot_fn * dot, llama_bell_dot2_fn * dot2);   // llama-belldots-avx2-fork.cpp, with the CPU check

bool llama_bell_dots_unrolled_fork(int type, int * act, llama_bell_dot_fn * dot, llama_bell_dot2_fn * dot2) {
#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
    if (llama_bell_dots_fork(type, act, dot, dot2)) {
        switch (type) {
            case GGML_TYPE_IQ2_S:   *dot = llama_dot_iq2_s_q8_K_avx2;   *dot2 = llama_dot2_iq2_s_q8_K_avx2;   return true;
            case GGML_TYPE_IQ2_XXS: *dot = llama_dot_iq2_xxs_q8_K_avx2; *dot2 = llama_dot2_iq2_xxs_q8_K_avx2; return true;
            case GGML_TYPE_IQ2_XS:  *dot = llama_dot_iq2_xs_q8_K_avx2;  *dot2 = llama_dot2_iq2_xs_q8_K_avx2;  return true;
            case GGML_TYPE_IQ3_XXS: *dot = llama_dot_iq3_xxs_q8_K_avx2; *dot2 = llama_dot2_iq3_xxs_q8_K_avx2; return true;
            case GGML_TYPE_IQ3_S:   *dot = llama_dot_iq3_s_q8_K_avx2;   *dot2 = llama_dot2_iq3_s_q8_K_avx2;   return true;
            default: break;
        }
    }
#endif
    (void) type; (void) act;
    *dot = nullptr; *dot2 = nullptr;
    return false;
}
}
