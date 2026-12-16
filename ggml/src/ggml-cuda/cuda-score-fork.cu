// fork: the score of this CUDA module for ggml_backend_load_best (cuda-score-fork.h); GGML_CUDA_ARCHS_FORK is the module's
// CMAKE_CUDA_ARCHITECTURES, set on this file only (CMakeLists.txt), so a new list recompiles nothing else
#include "cuda-score-fork.h"
#include "ggml-backend-impl.h"

#include <cuda_runtime.h>

#ifndef GGML_CUDA_ARCHS_FORK
#define GGML_CUDA_ARCHS_FORK ""
#endif

static int ggml_backend_cuda_score_fork() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { (void) cudaGetLastError(); return 0; }
    std::vector<int> cc;
    for (int i = 0; i < n; ++i) {
        int ma = 0, mi = 0;
        if (cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, i) != cudaSuccess ||
            cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, i) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
        cc.push_back(ma * 10 + mi);
    }
    return cuda_variant_score_fork(GGML_CUDA_ARCHS_FORK, cc);
}

GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_cuda_score_fork)
