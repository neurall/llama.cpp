// fork: the score of this CUDA (or HIP: the same sources, ggml-hip/CMakeLists.txt) module for ggml_backend_load_best (cuda-score-fork.h); GGML_CUDA_ARCHS_FORK is the module's
// CMAKE_CUDA_ARCHITECTURES, set on this file only (CMakeLists.txt), so a new list recompiles nothing else
#include "cuda-score-fork.h"
#include "ggml-backend-impl.h"
#include "kfile-archive-fork.h"
#include "../ggml-module-dir-fork.h"

#include <cstdlib>
#include <filesystem>

#if defined(GGML_USE_HIP)
#include "vendors/hip.h"
#elif defined(GGML_USE_MUSA)
#include "vendors/musa.h"
#else
#include "vendors/cuda.h"
#endif

#ifndef GGML_CUDA_ARCHS_FORK
#define GGML_CUDA_ARCHS_FORK ""
#endif

static int ggml_backend_cuda_score_fork() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { (void) cudaGetLastError(); return 0; }
#if defined(GGML_USE_HIP)
    std::vector<std::string> gfx;
    for (int i = 0; i < n; ++i) {
        hipDeviceProp_t p;
        if (hipGetDeviceProperties(&p, i) != hipSuccess) { (void) hipGetLastError(); return 0; }
        gfx.push_back(p.gcnArchName);
    }
    const int s = hip_variant_score_fork(GGML_CUDA_ARCHS_FORK, gfx);
    const char * kf = getenv("GGML_CUDA_KERNEL_FILES");   // 0: the embedded images only
    if (s == 0 && !(kf && std::string(kf) == "0")) {   // a card the module has no code for runs from kernels/amd/<gfx> (kfile-fork.cpp): the lowest score
        // or, in a release not started on this card yet, from kernels.zst. One such card is enough: one without kernels is left out
        const std::filesystem::path kernels = std::filesystem::path(ggml_module_dir_fork()) / "kernels";
        const auto packed = ggml_kf_archive_folders(kernels / "kernels.zst");
        std::error_code ec;
        for (const std::string & g : gfx) {
            const std::string f = "amd/" + g.substr(0, g.find(':'));
            if (packed.count(f) || std::filesystem::is_directory(kernels / f, ec)) { return 1; }
        }
        return 0;
    }
    return s;
#elif defined(GGML_USE_MUSA)
    return 0;   // no per-architecture MUSA modules: the loader takes the plain one
#else
    std::vector<int> cc;
    for (int i = 0; i < n; ++i) {
        int ma = 0, mi = 0;
        if (cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, i) != cudaSuccess ||
            cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, i) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
        cc.push_back(ma * 10 + mi);
    }
    return cuda_variant_score_fork(GGML_CUDA_ARCHS_FORK, cc);
#endif
}

GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_cuda_score_fork)
