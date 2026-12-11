#pragma once
// fork: MMA instructions only the flash-attention MMA kernel uses (s4 and e4m3 Q·K). Kept out of mma.cuh, which ~380 files include:
// a change here rebuilds only the FA MMA instances. Included by fattn-mma-load-fork.cuh.

#include "mma.cuh"

namespace ggml_cuda_mma {

    // fork: s4 m16n8k32. The register layout is the s8 m16n8k16 one (A: rows g and g + 8, B: column g, both the 32-bit word lane%4 of a 16-byte row),
    // each register holding 8 nibbles consecutive in k instead of 4 bytes. Own name: the operand types are those of the s8 m16n8k16 overload.
    static __device__ __forceinline__ void mma_s4(
            tile<16, 8, int> & D, const tile<16, 4, int> & A, const tile<8, 4, int> & B) {
#ifdef TURING_MMA_AVAILABLE
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
            : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3])
            : "r"(A.x[0]), "r"(A.x[1]), "r"(B.x[0]));
#else
        // On Turing m16n8k32 s4 mma is not available, use 2x m8n8k32 mma instead:
        asm("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
            : "+r"(D.x[0]), "+r"(D.x[1])
            : "r"(A.x[0]), "r"(B.x[0]));
        asm("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
            : "+r"(D.x[2]), "+r"(D.x[3])
            : "r"(A.x[1]), "r"(B.x[0]));
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
#else
        GGML_UNUSED_VARS(D, A, B);
        NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
    }

    // fork: e4m3 m16n8k32 with f32 accumulators (Ada sm_89, Hopper, Blackwell). Registers as the s8 m16n8k32 below: A 16x32 bytes in 4 ints
    // (rows g and g + 8, k words lane%4 and lane%4 + 4), B 32x8 in 2 ints (column g), C as tile<16, 8, float>. Own name: the operands are int tiles.
    static __device__ __forceinline__ void mma_e4m3(
            tile<16, 8, float> & D, const tile<16, 8, int> & A, const tile<8, 8, int> & B) {
#if defined(TURING_MMA_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE
        asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(D.x[0]), "+f"(D.x[1]), "+f"(D.x[2]), "+f"(D.x[3])
            : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B.x[0]), "r"(B.x[1]));
#else
        GGML_UNUSED_VARS(D, A, B);
        NO_DEVICE_CODE;
#endif // defined(TURING_MMA_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE
    }

} // namespace ggml_cuda_mma
