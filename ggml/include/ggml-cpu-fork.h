#pragma once
// fork: the CPU backend's fork API. Kept out of ggml-cpu.h.

#include "ggml-cpu.h"

#ifdef  __cplusplus
extern "C" {
#endif

    // fork: pick the faster form of the dot product of a quant type (default or AVX2 form, see ggml-cpu.c); done automatically before the first graph that uses the type
    GGML_BACKEND_API void ggml_cpu_tune_vec_dot(enum ggml_type type);
#ifdef  __cplusplus
}
#endif
