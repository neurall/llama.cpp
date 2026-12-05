#pragma once
// fork: hooks from libllama into the ggml scheduler (ggml-backend.cpp). Declared here, not in ggml-backend.h: a global header edit recompiles
// every file that includes it (54); this one is included only by the files that call the hooks. New scheduler knobs go here.
#include "ggml.h"

GGML_API void ggml_backend_nvtx_set_fork(void (*push)(const char *), void (*pop)(void));
GGML_API void ggml_backend_sched_dense_gpu_fork(int on);   // --moe dense-gpu: a layer's pinned dense weight on the card for batches the backend offloads
