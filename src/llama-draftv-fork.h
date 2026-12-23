#pragma once
#include "llama-arch.h"

// fork: a DFlash/DSpark draft's V over F16's ceiling. The CUDA attention converts every V cache (F16, BF16, Q8_0, F32) to F16 for its kernels: above 65504 it
// is Inf, the layer's output NaN and the draft guesses without its context. V is stored divided by this and attention's output multiplied by it: attention is
// linear in V, a power of two is exact. Only Ergo's draft needs it: by its weights (longest attn_v row of layer 4: 2978, the injected input's RMS up to 7.5
// over 8192 values) V stays under 2.1M = 32 x 65504; 64 leaves one factor of two. Every other draft: 1, its graph is unchanged
static inline float llama_draft_v_div_fork(llm_arch target) { return target == LLM_ARCH_ERGO ? 64.0f : 1.0f; }
