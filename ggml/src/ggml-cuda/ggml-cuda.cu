#include "ggml-fork-api.h"   // fork: GGML_FORK_API
#if defined(__linux__)
#ifdef __linux__
#include <execinfo.h>
#endif
#endif
#include "../ggml-evlog-fork.h"
#include "ggml-fork.h"   // fork API
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <nvtx3/nvToolsExt.h>   // fork: NVTX ranges for diagnostics (GGML_NVTX), Linux CUDA only
#else
// fork: no NVTX outside Linux builds: the ranges compile to nothing
#define nvtxRangePushA(x) ((void)(x))
#define nvtxRangePop() ((void)0)
#endif
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#ifdef GGML_USE_HIP
#include "ggml-cuda/mmvq.cuh"   // ggml_cuda_should_use_mmvq: what a GPU without rocBLAS kernels may run
#endif
#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common-arch.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-streams-fork.h"
#include "ggml-op-slots-fork.h"
#include "ggml-cuda/q8reuse-fork.h"
#include "ggml-cuda/fuse-miss-fork.h"
#include "ggml-cuda/chain-share-fork.h"
#if defined(_WIN32)
#include <process.h>   // _getpid
#endif
#include "ggml-cuda/fuse-why-fork.h"
extern "C" { GGML_API void ggml_gallocr_set_spread_fork(int n_nodes, size_t max_node_bytes, bool host_too); }   // ggml-alloc.c (fork, declared here: no header edit)
#include "ggml-cuda/mm-fork.cuh"   // the q8 reuse slots, the matmul scratch helpers in mm.cu
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fusion.cuh"
#include "ggml-cuda/fusion-fork.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/mm.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml-cuda/rel-bias-mask.cuh"
#include "ggml-cuda/moe-bell.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <unordered_set>
#include <chrono>
#include <charconv>
#include <cinttypes>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include "../ggml-kernel-counts-fork.h"
#include <unordered_map>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <fcntl.h>
#include <dirent.h>
#include <functional>
#include <dlfcn.h>
#include <elf.h>
#endif
#include "ggml-cuda/fa-set-fork.h"
#if defined(GGML_USE_HIP)
#include <filesystem>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>   // GetModuleHandleA: where rocblas.dll (and its kernel library) was loaded from
#else
#include <dlfcn.h>
#endif
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

static void ggml_cuda_error_vram(int device, const char * stmt, const char * msg);   // below (ggml_cuda_oom): throws when CUDA's own memory ran out inside a graph

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);
    ggml_cuda_error_vram(id, stmt, msg);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static void * ggml_cuda_host_malloc(size_t size);   // fork: defined below with the fork's pinning rules; HIP's staged copies call it first

static bool ggml_cuda_register_host_enabled() {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int def = 1;
#else
    // pinning the mmap'd model hung or slowed some Linux systems (#6149), and the open kernel modules cannot pin read-only memory
    const int def = 0;
#endif
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_REGISTER_HOST", def) != 0 && !ggml_cuda_pinned_memory_disabled();
    return enabled;
}

bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

extern "C" size_t ggml_backend_pool_left_fork(ggml_backend_dev_t dev);   // ggml-backend.cpp: the free run of a pool made before the load (no header edit)
// fork: --moe sim-vram (ggml-backend.cpp fakes the free memory): no room on the simulated card fails like a real out-of-memory, nothing is held
static bool ggml_cuda_sim_full(int device, size_t size) {
    if (!getenv("GGML_SIM_VRAM_MB")) {
        return false;
    }
    size_t free = 0, total = 0;
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device);
    ggml_backend_dev_memory(dev, &free, &total);
    return size > free - std::min(free, ggml_backend_pool_left_fork(dev));   // the free blocks of the card's pool are no room beside it
}

static std::shared_mutex g_kmeasure_mu;   // fork: held by the kernels' measure (ggml_cuda_kmeasure_fork); device allocations and free-memory reads wait for it

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    if (ggml_cuda_sim_full(device, size)) {
        return cudaErrorMemoryAllocation;
    }
    std::shared_lock<std::shared_mutex> kmeasure_wait(g_kmeasure_mu);   // after the simulated card's check: it reads free memory, which takes the lock too
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}

// rocBLAS loads its GEMM kernels per GPU from <its dir>/rocblas/library (TensileLibrary*_gfxNNNN*); without a file for this GPU its first GEMM ends the
// process (ROCm 6.4 on Windows, Radeon 780M: "Cannot read ...TensileLibrary.dat ... for GPU arch : gfx1103", exit code 0). An unknown layout counts as ok.
static bool ggml_cuda_hip_blas_has_arch(const char * gcn_arch) {
    std::string arch(gcn_arch);
    arch = arch.substr(0, arch.find(':'));   // "gfx1103:sramecc-:xnack-"
    std::string dir;
    if (const char * e = getenv("ROCBLAS_TENSILE_LIBPATH")) {
        dir = e;
    } else {
#ifdef _WIN32
        char p[MAX_PATH];
        HMODULE h = GetModuleHandleA("rocblas.dll");
        if (h && GetModuleFileNameA(h, p, MAX_PATH)) { dir = p; dir = dir.substr(0, dir.find_last_of("\\/")) + "\\rocblas\\library"; }
#else
        Dl_info di;
        if (dladdr((void *) &hipblasCreate, &di) && di.dli_fname) { dir = di.dli_fname; dir = dir.substr(0, dir.find_last_of('/')) + "/rocblas/library"; }
#endif
    }
    std::error_code ec;
    if (dir.empty()) {
        return true;
    }
    if (!std::filesystem::is_directory(dir, ec)) {
#ifdef _WIN32
        return false;   // rocblas.dll found but no rocblas\library next to it (the release zip ships none): every rocBLAS GEMM would fail
#else
        return true;    // distro packages keep the kernels elsewhere (Debian: <libdir>/rocblas/<version>/library)
#endif
    }
    for (const auto & f : std::filesystem::directory_iterator(dir, ec)) {
        if (f.path().filename().string().find(arch) != std::string::npos) {
            return true;
        }
    }
    return false;
}
#endif // defined(GGML_USE_HIP)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// fork: the driver's launch queues at their largest, set when this library loads: the driver reads the value once, at its first call, and the kernel files' and the
// backend score's card count come before ggml_cuda_init. Set there it was too late: 1021 launches a stream instead of 4093. A value the user set stays. A prompt pass
// that is no CUDA graph (its shape changes with the cells) queues more than the default holds: the host blocked in cuLaunchKernel until the card drained, so under the
// micro-batch pipeline the next pass reached the first card late (Qwen4 16k two cards, passes of 4096, 5598 / 6639 -> 6357 / 7525 prompt t/s, 2026-12-12; Qwen3.8 27B,
// 2048 tokens in passes of 256: the first card waited 84-93 ms between passes, 6-21 with the queues at 4x, 2026-12-26)
static const bool g_cuda_launch_queues_fork = [] {
    if (getenv("CUDA_SCALE_LAUNCH_QUEUES") == nullptr) {
#ifdef _WIN32
        _putenv_s("CUDA_SCALE_LAUNCH_QUEUES", "4x");
#else
        setenv("CUDA_SCALE_LAUNCH_QUEUES", "4x", 0);
#endif
    }
    return true;
}();
#endif

#if !defined(GGML_USE_MUSA)
extern "C" void ggml_kf_flush_fork();   // kfile-fork.cpp: registers the .cu files' kernels from the kernel folders of the cards present
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
extern "C" int  ggml_kf_sim_cc_fork();   // tests: the compute capability every card counts as, 0 the real one
#endif
extern "C" int  ggml_kf_served_fork(int card);   // whether they serve a card
#endif

static ggml_cuda_device_info ggml_cuda_init() {
#if !defined(GGML_USE_MUSA)
    ggml_kf_flush_fork();
#endif
    // fork: ggml-base and this backend must agree on the tbq3_0 block (QK_TBQ3_FORK, cmake GGML_TBQ3_QK), else the blocks are read at the wrong size
    GGML_ASSERT(ggml_blck_size(GGML_TYPE_TBQ3_0) == QK_TBQ3_0 && ggml_type_size(GGML_TYPE_TBQ3_0) == sizeof(block_tbq3_0));
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    int served[GGML_CUDA_MAX_DEVICES] = {}, n_served = 0;   // fork: without the cards that have no kernel files (kfile-fork.cpp names each)
    for (int id = 0; id < info.physical_device_count; ++id) {
#if !defined(GGML_USE_MUSA)
        if (!ggml_kf_served_fork(id)) { continue; }
#endif
        served[n_served++] = id;
    }
    info.device_count = n_served;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && n_served > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = served[id % n_served];
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    CUDA_CHECK(cudaDriverGetVersion(&info.driver_version));
    CUDA_CHECK(cudaRuntimeGetVersion(&info.runtime_version));
    GGML_LOG_INFO("%s: driver %d.%d, runtime %d.%d\n", __func__,
                  info.driver_version / 1000, info.driver_version % 1000 / 10,
                  info.runtime_version / 1000, info.runtime_version % 1000 / 10);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
        info.devices[id].blas_ok = ggml_cuda_hip_blas_has_arch(prop.gcnArchName);
        if (!info.devices[id].blas_ok) {
            GGML_LOG_WARN("  Device %d: rocBLAS has no kernels for %s: matrix multiplies that need BLAS run on the CPU\n", id, prop.gcnArchName);
        }
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#elif defined(GGML_USE_HGGC)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_HGGC + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
#if !defined(GGML_USE_MUSA)
        if (const int s = ggml_kf_sim_cc_fork()) {
            prop.major = s / 10;
            prop.minor = s % 10;
            if (s < 70) { prop.sharedMemPerBlockOptin = 0; }
        }
        if (prop.sharedMemPerBlockOptin == 0) { prop.sharedMemPerBlockOptin = prop.sharedMemPerBlock; }   // a card without the opt-in for more (before Volta)
#endif
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[id % n_served].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

#ifdef GGML_CUDA_USE_CUB
// fork: whether CUB's kernels exist for the current card: those of a card under Turing come from CUDA 12, whose CUB names them differently (sum.cu, mean.cu,
// cumsum.cu, argsort.cu, top-k.cu run their other paths there)
bool ggml_cuda_cub_fork() {
    return ggml_cuda_info().devices[ggml_cuda_get_device()].cc >= GGML_CUDA_CC_TURING;
}
#endif  // GGML_CUDA_USE_CUB

// #define DEBUG_CUDA_MALLOC

// fork (user 2026-10-25: "we don't want an out-of-memory crash, we want try/catch recovery where it happens, ideally prevented"): a CUDA out-of-memory
// while a graph is evaluated -- the memory pool growing for an op's temporaries, a CUDA graph being instantiated -- is thrown here, not aborted.
// ggml_backend_cuda_graph_compute catches it and abandons that graph (open capture ended and dropped, streams synchronized, cached CUDA graph executables
// freed). A CUDA graph that did not fit before any of the graph ran: the graph runs at once without one. Otherwise it returns GGML_STATUS_ALLOC_FAILED
// and llama_context::decode takes the failed call back and runs it again (with the share of the pass that fits after a pool out-of-memory). Before, CUDA_CHECK
// aborted the process: the server restarted and the request was lost (MiMo 200k prompt at 186k cells: cuMemCreate of the pool on CUDA1, 82 MiB free beside
// the expert pool; MiMo with mmap weights: cudaGraphInstantiate on its third 128-token call).
struct ggml_cuda_oom {
    int          device;
    size_t       bytes;   // what was asked for, 0 = not known (a CUDA graph's instantiation)
    const char * where;
    double       fit = 0; // the share of the pass's pool temporaries that fits (ggml_cuda_oom_fit), 0 = not known; < 0: CUDA's own memory, -2: before any of the graph ran (the kernel-load guard)
};
// The pool holds `have` bytes, the allocation that failed asked for `ask` more, and `free` bytes of the card are left: the pass needs at least have + ask and can have
// have + free, so about that share of its tokens x cells fits (llama_context::decode cuts the retried pass to it, less a safety, instead of halving it).
static double ggml_cuda_oom_fit(int device, size_t have, size_t ask) {
    size_t free_b = 0, total_b = 0;
    (void) cudaMemGetInfo(&free_b, &total_b);
    (void) cudaGetLastError();
    if (getenv("GGML_SIM_VRAM_MB")) {   // --moe sim-vram: the simulated card's free memory
        ggml_backend_dev_memory(ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device), &free_b, &total_b);
    }
    return (double) (have + free_b) / (double) std::max<size_t>(1, have + ask);
}
static ggml_cuda_oom    g_cuda_last_oom  = { -1, 0, "", 0.0 };   // the last one caught, for libllama (ggml_backend_cuda_last_oom_fork)
static std::atomic<int> g_cuda_oom_count { 0 };
static thread_local int g_cuda_chunks_run = 0;   // CUDA graph chunks of the graph being computed that were launched (they ran, or run now)
static thread_local const ggml_tensor * g_cuda_oom_node = nullptr;   // the node being computed (or captured) now
static thread_local int g_cuda_in_compute = 0;   // inside ggml_backend_cuda_graph_compute: a failure there is caught (ggml_cuda_oom)
static std::atomic<bool> g_cuda_room_on_fork[GGML_CUDA_MAX_DEVICES] = {};      // the card's pool has a room for CUDA at its tail (ggml_backend_cuda_set_room_fork)
static std::atomic<bool> g_cuda_trim_on_fork[GGML_CUDA_MAX_DEVICES] = {};      // a pool without such a room fills the card: recorded graphs are trimmed too (ggml_backend_cuda_graphs_trim_on_fork)
static std::atomic<int>  g_cuda_load_trips_fork[GGML_CUDA_MAX_DEVICES] = {};   // guard trips in a row without room (ggml_cuda_kernel_load_guard_fork)
#include "load-guard-fork.h"
// fork: graphs and CUDA's room, counted per card since the start for the cache (llama_moe_cache_vram_watch_fork holds the room's give-back for the first,
// lends the tail area once more for the second; load-guard-fork.h ggml_cuda_graph_asks_room)
static std::atomic<uint64_t> g_cuda_graph_wait_fork[GGML_CUDA_MAX_DEVICES] = {};   // graph runs in their warmup: the next run with the same tensors records the graph
static std::atomic<uint64_t> g_cuda_graph_asks_fork[GGML_CUDA_MAX_DEVICES] = {};   // refused recordings that ask for room
static std::atomic<uint64_t> g_cuda_graph_recs_fork[GGML_CUDA_MAX_DEVICES] = {};   // recordings
// the most nodes a context's recorded graphs held on a card (ggml_cuda_graph_has_place). shortcut: one number per card, read against one context's graphs;
// with a draft's context beside the main one the smaller of the two gets places it never held, bounded by the three quarters of the kept bytes
// (ggml_cuda_graph_may_record); upgrade to a number per context when a draft's graphs are seen to take the main context's places
static std::atomic<size_t> g_cuda_graph_peak_fork[GGML_CUDA_MAX_DEVICES] = {};
static std::atomic<bool>   g_cuda_graph_tight_fork[GGML_CUDA_MAX_DEVICES] = {};   // the last look found less free than the kept bytes (ggml_cuda_graph_idle_goes)
static std::atomic<bool>   g_cuda_graph_place_fork { true };   // --moe graph-place=0: a destroyed graph's place is not used (ggml_backend_cuda_graph_place_set_fork)
static void ggml_backend_cuda_graph_place_set_fork(int on) { g_cuda_graph_place_fork.store(on != 0); }
static void ggml_backend_cuda_graph_counts_fork(int device, uint64_t * wait, uint64_t * asks, uint64_t * recs) {
    const bool ok = device >= 0 && device < GGML_CUDA_MAX_DEVICES;
    *wait = ok ? g_cuda_graph_wait_fork[device].load(std::memory_order_relaxed) : 0;
    *asks = ok ? g_cuda_graph_asks_fork[device].load(std::memory_order_relaxed) : 0;
    *recs = ok ? g_cuda_graph_recs_fork[device].load(std::memory_order_relaxed) : 0;
}

// fork (2026-11-16, gainers: glm-i, mimo-i, qni3-i, qni4-i): CUDA's own memory ran out inside a graph -- a kernel loaded on its first use (lazy loading:
// cudaFuncGetAttributes, cudaFuncSetAttribute, a launch) or cuBLAS loading its kernels or workspace -- while the expert pool held the rest of the card
// (the second request's new kernels, 1 MiB free). Thrown instead of aborting, marked fit = -1: libllama gives CUDA room from the pool
// (llama_moe_cache_room_oom_fork) and runs the call again. Outside a graph, or any other error: ggml_cuda_error aborts as before.
static void ggml_cuda_error_vram(int device, const char * stmt, const char * msg) {
    if (g_cuda_in_compute <= 0 || msg == nullptr) {
        return;
    }
    bool vram = strcmp(msg, "out of memory") == 0;
    if (!vram && (strcmp(msg, "the resource allocation failed") == 0 || strcmp(msg, "the requested functionality is not supported") == 0)) {
        size_t f = 0, t = 0;   // what cuBLAS says when it could not load or allocate on a full card; on a card with room it is a real error
        vram = cudaMemGetInfo(&f, &t) == cudaSuccess && f < ((size_t) 64 << 20);
    }
    (void) cudaGetLastError();
    if (vram) {
        throw ggml_cuda_oom{device, 0, stmt, -1.0};
    }
}

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        if (err == cudaErrorMemoryAllocation) {   // fork: still no room after the flush: caught by ggml_backend_cuda_graph_compute (ggml_cuda_oom)
            (void) cudaGetLastError();
            throw ggml_cuda_oom{device, look_ahead_size, "memory pool", ggml_cuda_oom_fit(device, pool_size, look_ahead_size)};
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            if (pool_size > 0) { CU_CHECK(cuMemUnmap(pool_addr, pool_size)); }   // fork: the first allocation can have failed (ggml_cuda_oom): nothing is mapped
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            {
                const bool sim_full = ggml_cuda_sim_full(device, reserve_size);
                std::shared_lock<std::shared_mutex> kmeasure_wait(g_kmeasure_mu);   // fork: not during the kernels' measure (ggml_cuda_kmeasure_fork)
                const CUresult cr = sim_full ? CUDA_ERROR_OUT_OF_MEMORY : cuMemCreate(&handle, reserve_size, &prop, 0);
                if (cr == CUDA_ERROR_OUT_OF_MEMORY) {   // fork: caught by ggml_backend_cuda_graph_compute (ggml_cuda_oom); the pool is unchanged
                    throw ggml_cuda_oom{device, reserve_size, "memory pool", ggml_cuda_oom_fit(device, pool_size, reserve_size)};
                }
                CU_CHECK(cr);
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// fork: a scratch region per device inside memory the caller owns (the expert-cache pool lends it per graph, llama_moe_cache_alias_fork).
// While it is set, the main stream's temporary buffers (quantized activations, expert-sorted copies, cuBLAS scratch) are taken from it in
// stack order instead of the device pool, so they never stay mapped after the graph (the VMM pool keeps its peak forever). What does not fit
// goes to the device pool as before. The high-water mark counts what was asked for, whether it fitted or not, so the caller learns the need.
// The region serves only the backend context that lent it (owner): the region stays set from one lend to the next, and another context on the same card
// (a DSpark draft between two target steps) would otherwise take its scratch from blocks lent to the target's graph, on its own stream, and add its own asks
// to the high-water mark the next lend compares against (2026-10-27: "SCRATCH SHORT" 5.28 MB asked against 2.64 MB lent after depth-3 draft steps).
struct ggml_cuda_scratch_region {
    char * base = nullptr;
    size_t cap  = 0;
    size_t top  = 0;
    size_t hwm  = 0;
    const void * owner = nullptr;   // the ggml_backend_cuda_context the region serves (nullptr: any, the caller did not say)
    struct piece { size_t off, size; bool freed; int st = 0; const ggml_tensor * who = nullptr; };   // st: the side stream a piece of the top belongs to
    std::vector<piece> live;
    // the side streams of a planned graph (ggml-streams-fork.h) take from the top, downwards: their kernels run beside the main stream's, whose scratch at
    // the bottom is handed out again from one launch to the next. A piece of the top goes again only to the stream that had it (a stream's kernels run
    // one after another, two side streams' at the same time), and the top is free again when the streams were joined (ggml_cuda_scratch_side_join_fork)
    size_t side_used = 0;
    std::vector<piece> side_live;
};
static ggml_cuda_scratch_region g_cuda_scratch[GGML_CUDA_MAX_DEVICES];

struct ggml_cuda_pool_scratch : public ggml_cuda_pool {
    int device;
    const void * ctx;   // the backend context whose main stream this pool serves: it takes from the region only when the region is lent to it
    std::unique_ptr<ggml_cuda_pool> inner;
    ggml_cuda_pool_scratch(int device, const void * ctx, std::unique_ptr<ggml_cuda_pool> inner) : device(device), ctx(ctx), inner(std::move(inner)) {}

    void * alloc(size_t size, size_t * actual_size) override {
        ggml_cuda_scratch_region & s = g_cuda_scratch[device];
        if (s.base != nullptr && size > 0 && (s.owner == nullptr || s.owner == ctx)) {
            const size_t off = GGML_PAD(s.top, 256);
            s.hwm = std::max(s.hwm, off + size + s.side_used);
            if (off + size + s.side_used <= s.cap) {
                s.live.push_back({ off, size, false, 0, g_cuda_oom_node });
                s.top = off + size;
                *actual_size = size;
                return s.base + off;
            }
            scratch_short_dbg(s, size);
        }
        return inner->alloc(size, actual_size);
    }

    // GGML_CUDA_SCRATCH_DEBUG: an ask the region cannot hold, with the op it came from and the pieces under it (which earlier op still holds them)
    static void scratch_short_dbg(const ggml_cuda_scratch_region & s, size_t size) {
        static const bool dbg = getenv("GGML_CUDA_SCRATCH_DEBUG") != nullptr;
        static int said = 0;
        if (!dbg || said++ >= 40) { return; }
        const ggml_tensor * t = g_cuda_oom_node;
        GGML_LOG_WARN("scratch short: %zu asked by %s (%s), region %zu, top %zu, side %zu, %zu pieces:\n", size, t ? t->name : "?", t ? ggml_op_desc(t) : "?",
                s.cap, s.top, s.side_used, s.live.size());
        for (const auto & p : s.live) {
            GGML_LOG_WARN("scratch short:   piece +%zu %zu%s of %s\n", p.off, p.size, p.freed ? " (freed)" : "", p.who ? p.who->name : "?");
        }
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_scratch_region & s = g_cuda_scratch[device];
        if (s.base != nullptr && (char *) ptr >= s.base && (char *) ptr < s.base + s.cap) {
            const size_t off = (size_t) ((char *) ptr - s.base);
            for (size_t i = s.live.size(); i-- > 0; ) {
                if (s.live[i].off == off && !s.live[i].freed) { s.live[i].freed = true; break; }
            }
            while (!s.live.empty() && s.live.back().freed) { s.live.pop_back(); }
            s.top = s.live.empty() ? 0 : s.live.back().off + s.live.back().size;
            return;
        }
        inner->free(ptr, size);
    }
};

struct ggml_cuda_pool_scratch_side : public ggml_cuda_pool {
    int device;
    int st;   // the side stream this pool serves
    const void * ctx;
    std::unique_ptr<ggml_cuda_pool> inner;
    ggml_cuda_pool_scratch_side(int device, int st, const void * ctx, std::unique_ptr<ggml_cuda_pool> inner) : device(device), st(st), ctx(ctx), inner(std::move(inner)) {}

    void * alloc(size_t size, size_t * actual_size) override {
        ggml_cuda_scratch_region & s = g_cuda_scratch[device];
        if (s.base != nullptr && size > 0 && (s.owner == nullptr || s.owner == ctx)) {
            for (auto & p : s.side_live) {   // a piece this stream had: its earlier kernel has run when the next one of the stream starts
                if (p.freed && p.st == st && p.size >= size) {
                    p.freed = false;
                    *actual_size = size;
                    return s.base + p.off;
                }
            }
            const size_t bottom = GGML_PAD(s.top, 256);
            s.hwm = std::max(s.hwm, bottom + s.side_used + GGML_PAD(size, 256));
            if (s.cap >= s.side_used + size) {
                const size_t off = (s.cap - s.side_used - size) & ~(size_t) 255;
                if (off >= bottom) {
                    s.side_live.push_back({ off, size, false, st });
                    s.side_used = s.cap - off;
                    *actual_size = size;
                    return s.base + off;
                }
            }
        }
        return inner->alloc(size, actual_size);
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_scratch_region & s = g_cuda_scratch[device];
        if (s.base != nullptr && (char *) ptr >= s.base && (char *) ptr < s.base + s.cap) {
            const size_t off = (size_t) ((char *) ptr - s.base);
            for (size_t i = s.side_live.size(); i-- > 0; ) {
                if (s.side_live[i].off == off && !s.side_live[i].freed) { s.side_live[i].freed = true; break; }
            }
            return;   // kept for its stream until the streams are joined: another side stream's kernel may run while this one's still does
        }
        inner->free(ptr, size);
    }
};
// every side stream was joined into the main one: no kernel reads the top of the region any more
static void ggml_cuda_scratch_side_join_fork(int device) {
    ggml_cuda_scratch_region & s = g_cuda_scratch[device];
    for (const auto & p : s.side_live) {
        if (!p.freed) { return; }
    }
    s.side_live.clear();
    s.side_used = 0;
}

// fork: the CUDA driver API version (e.g. 13040), for the key of the VRAM need the engine stores per driver
static int ggml_backend_cuda_driver_version_fork(void) {
    int v = 0;
    if (cudaDriverGetVersion(&v) != cudaSuccess) { v = 0; }
    return v;
}

// set (buf != NULL: cap bytes of buf from off) or clear the scratch region of a device for the backend `owner` (the one whose graph the region is lent to;
// NULL: any backend); returns the high-water mark since the last call and resets it. The engine names the region by buffer and offset, the hook Vulkan has too
static size_t ggml_backend_cuda_scratch_fork(int device, ggml_backend_buffer_t buf, size_t off, size_t cap, ggml_backend_t owner) {
    void * base = buf ? (char *) ggml_backend_buffer_get_base(buf) + off : nullptr;
    ggml_cuda_scratch_region & s = g_cuda_scratch[device];
    const size_t hwm = s.hwm;
    if (s.live.empty() && s.side_live.empty()) {   // never move a region that still holds live buffers
        s.base  = (char *) base;
        s.cap   = base ? cap : 0;
        s.top   = 0;
        s.owner = base && owner ? owner->context : nullptr;
    } else if (s.base != (char *) base) {
        // The caller has laid out its memory for the new place (graph, scratch, staging slots, see llama_moe_cache_alias_fork): a region that stays behind
        // overlaps whatever was put there. This must not happen between two graphs (every user frees its buffers before its operation returns); reported
        // so that it is seen if it ever does.
        static int warned = 0;
        if (warned++ < 8) {
            GGML_LOG_WARN("%s: scratch region of CUDA%d NOT moved (%zu buffers still live, %zu bytes in use): it stays at %p, the caller asked for %p\n", __func__,
                    device, s.live.size(), s.top, (void *) s.base, base);
        }
    }
    {
        static const bool dbg = getenv("GGML_CUDA_SCRATCH_DEBUG") != nullptr;
        if (dbg) { GGML_LOG_WARN("%s: CUDA%d scratch %p + %zu (asked %p + %zu), %zu live, high-water mark of the last graph %zu\n", __func__, device, (void *) s.base, s.cap, base, cap, s.live.size(), hwm); }
    }
    s.hwm = 0;
    return hwm;
}

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    std::unique_ptr<ggml_cuda_pool> p;
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        p.reset(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    if (!p) {
        p.reset(new ggml_cuda_pool_leg(ctx, device));
    }
    if (stream_no == 0) {   // fork: the main stream may take its scratch from a region the caller lends (ggml_backend_cuda_scratch_fork)
        p.reset(new ggml_cuda_pool_scratch(device, &ctx, std::move(p)));
    } else if (stream_no < GGML_STREAMS_MAX) {   // and the side streams of a planned graph from the same region's top
        p.reset(new ggml_cuda_pool_scratch_side(device, stream_no, &ctx, std::move(p)));
    }
    return p;
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()),
    internal_async(std::make_unique<ggml_cuda_internal_async>()) {
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // Sweep every 5s during active use, evicting graphs unused for at least 10s.
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != first_node_ptr && ggml_cuda_graph_idle_goes(time_now - it->second->last_used_time, !it->second->instances.empty(),
                    g_cuda_graph_tight_fork[device].load(std::memory_order_relaxed))) {
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// fork: which one-token matrices take as many rows a block as it has warps on Ampere (mmvq-impl-fork.cuh): 0 none, 1 the types under 4 bits a weight, 2 all.
// GGML_CUDA_MMVQ_AMPERE=N (--moe matvec-rows=N)
int ggml_cuda_mmvq_ampere_fork(int device) {
    GGML_UNUSED(device);
    static const int v = getenv("GGML_CUDA_MMVQ_AMPERE") ? atoi(getenv("GGML_CUDA_MMVQ_AMPERE")) : 1;
    return v;
}

// cuda buffer

struct ggml_backend_cuda_buffer_context;
static void ggml_cuda_room_free(ggml_backend_cuda_buffer_context & c);   // below: unmaps a room buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;
    // fork: an expert pool buffer on VMM (ggml_backend_cuda_room_buffer_fork): its last room_max bytes are mapped in chunks of vmm_gran that go back to
    // CUDA (unmapped: the room for CUDA's own memory, kernels loaded on first use, cuBLAS) and come back (mapped again); the rest is one allocation.
    // vmm_size 0: a cudaMalloc buffer
    size_t vmm_size = 0, vmm_gran = 0, room_max = 0, room = 0;
    std::vector<uint8_t> room_mapped;
    // what lies before the room is mapped in pieces: those that nobody uses go back to the driver while the model waits (ggml_backend_cuda_pieces_fork)
    static constexpr size_t PIECE = (size_t) 64 << 20; // suspect: smaller ones give more back and take longer to map, 350 of them are a card
    std::vector<uint8_t> piece_mapped;
    size_t driver_free = 0; // what the driver had free before the first piece went: kernels loaded on first use need it again when the pieces come back
    size_t piece_bytes(size_t i) const { return std::min(PIECE, vmm_size - room_max - i * PIECE); }

#ifdef GGML_USE_HIP
    // hipMemcpyAsync() from pageable memory keeps the source range mapped for DMA.
    // For mmap() models this can exceed the resident memory limit and hang (ggml-org/llama.cpp#19482).
    // Stage large uploads through a 2x1 MiB pinned buffer on two streams.
    // Stream ordering synchronizes each host memcpy with its H2D DMA.

    static constexpr size_t staged_memcpy_min_bytes  = 128 * 1024 * 1024;
    static constexpr size_t staged_memcpy_chunk_size =   1 * 1024 * 1024;

    struct upload_chunk {
        char       * dst;
        const char * src;
        size_t       row_size;
        size_t       stride_src;
        size_t       n_rows;
    };

    static void upload_memcpy(void * user_data) {
        auto * c = (upload_chunk *) user_data;
        if (c->stride_src == c->row_size || c->n_rows == 1) {
            memcpy(c->dst, c->src, c->row_size * c->n_rows);
        } else {
            for (size_t r = 0; r < c->n_rows; r++) {
                memcpy(c->dst + r*c->row_size, c->src + r*c->stride_src, c->row_size);
            }
        }
    }

    std::mutex   staged_mutex;
    cudaStream_t staged_stream   = nullptr;
    char *       staged_host_buf = nullptr;

    bool memcpy_host_to_device_staged(
            char * dst, size_t stride_dst,
            const char * src, size_t stride_src,
            size_t row_size, size_t n_rows, cudaStream_t stream) {
        if (row_size == 0 || n_rows == 0) {
            return true;
        }

        std::lock_guard<std::mutex> lock(staged_mutex);

        if (staged_host_buf == nullptr) {
            staged_host_buf = (char *) ggml_cuda_host_malloc(2 * staged_memcpy_chunk_size);
            if (staged_host_buf == nullptr) {
                return false;
            }
        }

        if (staged_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&staged_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }

        cudaStream_t strm[2] = { stream, staged_stream };
        std::vector<upload_chunk> chunks;

        if (row_size < staged_memcpy_chunk_size && n_rows > 1) {
            const size_t rows_per_chunk = staged_memcpy_chunk_size / row_size;
            const size_t n_chunks       = (n_rows + rows_per_chunk - 1) / rows_per_chunk;
            chunks.reserve(n_chunks);

            for (size_t r = 0, i = 0; r < n_rows; r += rows_per_chunk, i++) {
                const size_t chunk_rows = std::min(rows_per_chunk, n_rows - r);
                const int    s          = i % 2;
                char *       h          = staged_host_buf + s*staged_memcpy_chunk_size;

                chunks.push_back({ h, src + r*stride_src, row_size, stride_src, chunk_rows });
                CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                if (stride_dst == row_size) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        dst + r*stride_dst, h, row_size*chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                } else {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        dst + r*stride_dst, stride_dst, h, row_size, row_size, chunk_rows, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        } else {
            const size_t chunk_size     = std::min(row_size, staged_memcpy_chunk_size);
            const size_t chunks_per_row = (row_size + chunk_size - 1) / chunk_size;
            chunks.reserve(n_rows * chunks_per_row);

            for (size_t r = 0; r < n_rows; r++) {
                for (size_t c = 0; c < chunks_per_row; c++) {
                    const size_t nbytes = std::min(chunk_size, row_size - c*chunk_size);
                    const int    s      = (r*chunks_per_row + c) % 2;
                    char *       h      = staged_host_buf + s*staged_memcpy_chunk_size;

                    chunks.push_back({ h, src + r*stride_src + c*chunk_size, nbytes, nbytes, 1 });
                    CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                    CUDA_CHECK(cudaMemcpyAsync(dst + r*stride_dst + c*chunk_size, h, nbytes, cudaMemcpyHostToDevice, strm[s]));
                }
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(strm[0]));
        CUDA_CHECK(cudaStreamSynchronize(strm[1]));

        return true;
    }
#endif // GGML_USE_HIP

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
#ifdef GGML_USE_HIP
        if (staged_host_buf != nullptr) {
            CUDA_CHECK(cudaFreeHost(staged_host_buf));
        }
        if (staged_stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(staged_stream));
        }
#endif // GGML_USE_HIP
        if (vmm_size > 0) {
            ggml_cuda_room_free(*this);
            return;
        }
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

extern "C" void ggml_backend_fork_pool_access(const struct ggml_tensor * t, const void * ptr, size_t len, const char * op);   // ggml-backend.cpp: the pool guard (no header edit)

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            ggml_backend_fork_pool_access(tensor, (char *)tensor->data + original_size, padded_size - original_size, "init_tensor padding clear");
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// Diagnostic, for testing only: GGML_CUDA_H2D_CAP=<device>:<GB/s>[,<device>:<GB/s>...] caps the host->device copy rate of a GPU, e.g. GGML_CUDA_H2D_CAP=0:1.5
// makes device 0 behave like a card on a narrow link. Why it exists: users will have cards on x4 slots, PCIe 2/3 links or x1 risers, and the prefill GPU selection
// (which cards take part in a prompt pass) must be tested on such links without owning the hardware. The value is the allowed upload bandwidth, not a slot type.
// How: a token bucket per device and direction. Each copy of `size` bytes holds the link from when its stream reaches it (or the end of the copy before it, the later)
// for size / cap; a host function queued after the copy on the same stream waits until then, so the stream, its events and everything queued behind them wait as
// behind a narrow link, while the thread that queued the copy goes on queuing kernels (the old wait on that thread also held back the cache's compute: the cache
// queues its uploads between a layer's kernels). A single copy takes size / cap too, so every probe (llama.cpp's device order, early_link_gbs, the GPU probe) measures the cap.
// fork, --moe simlink=16,4 (GGML_CUDA_SIMLINK, common/arg.cpp): PCIe lanes per device in device order; a card below 16 is capped at its measured upload rate x lanes/16,
// measured here before the first copy (user 2026-11-13: PC1's x4 card is gone, "whatever was measured as pcie bw for 2nd gpu div it by 4"). The cap holds each way: copies
// into the card (uploads, the arriving half of a copy between cards) and out of it (the leaving half) are paced separately, as PCIe carries both directions at once.
// fork: the bytes each card took from host memory so far, whichever path queued the copy (GET /moe/stats: the live view's link rate). Counted here because the three
// entry points that carry every weight upload all pass through this function.
static std::atomic<uint64_t> g_h2d_bytes_fork[GGML_CUDA_MAX_DEVICES];
static double ggml_cuda_link_measure(int device) {   // pinned host to device GB/s, the fastest of three 64 MiB copies after a warm-up (as early_link_gbs), 0 when it cannot allocate
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    CUDA_CHECK(cudaSetDevice(ggml_cuda_get_physical_device(device)));
    const size_t n = 64u << 20;
    void * h = nullptr, * d = nullptr;
    double best = 0.0;
    if (cudaMallocHost(&h, n) == cudaSuccess && cudaMalloc(&d, n) == cudaSuccess) {
        for (int r = 0; r < 4; ++r) {
            const int64_t t0 = ggml_time_us();
            CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice));
            if (r > 0) { best = std::max(best, (double) n / (double) std::max<int64_t>(1, ggml_time_us() - t0) / 1e3); }
        }
    }
    if (d) { CUDA_CHECK(cudaFree(d)); }
    if (h) { CUDA_CHECK(cudaFreeHost(h)); }
    (void) cudaGetLastError();   // a failed allocation leaves no error behind for the next kernel launch's check
    CUDA_CHECK(cudaSetDevice(cur));
    return best;
}
static const double * ggml_cuda_link_caps() {   // GB/s each way per device, 0: no cap. Set once, before the first copy is paced.
    static double caps[GGML_CUDA_MAX_DEVICES] = {};
    static std::once_flag once;
    std::call_once(once, [] {
        if (const char * e = getenv("GGML_CUDA_H2D_CAP")) {
            for (const char * p = e; p && *p; ) {
                int d = -1; double g = 0; int n = 0;
                if (sscanf(p, "%d:%lf%n", &d, &g, &n) >= 2 && d >= 0 && d < GGML_CUDA_MAX_DEVICES && g > 0) { caps[d] = g; }
                p = strchr(p + (n > 0 ? n : 1), ',');
                if (p) { ++p; }
            }
        }
        const char * s = getenv("GGML_CUDA_SIMLINK");
        for (int d = 0; s && *s && d < ggml_cuda_info().device_count; ++d) {
            const int lanes = atoi(s);
            if (lanes > 0 && lanes < 16) {
                const double m = ggml_cuda_link_measure(d);
                if (m > 0.0) { caps[d] = m * lanes / 16.0; }
                GGML_LOG_WARN("simlink: CUDA%d copies capped at %.2f GB/s each way (measured %.2f GB/s, x%d of x16)\n", d, caps[d], m, lanes);
            }
            s = strchr(s, ',');
            s = s ? s + 1 : nullptr;
        }
    });
    return caps;
}
#ifndef CUDART_CB
#define CUDART_CB   // HIP and MUSA host callbacks have no calling-convention macro (fork: the Linux HIP module failed to build on these)
#endif
struct ggml_cuda_link_use { int device, out; size_t size; int64_t t0; };
static void CUDART_CB ggml_cuda_link_begin_cb(void * p) { ((ggml_cuda_link_use *) p)->t0 = ggml_time_us(); }   // the stream reached the copy
static void CUDART_CB ggml_cuda_link_end_cb(void * p) {
    const ggml_cuda_link_use u = *(const ggml_cuda_link_use *) p;
    delete (ggml_cuda_link_use *) p;
    static std::mutex mu;
    static int64_t busy_until[GGML_CUDA_MAX_DEVICES][2] = {};
    int64_t wait_us;
    {
        std::lock_guard<std::mutex> lk(mu);
        const int64_t start = std::max(u.t0, busy_until[u.device][u.out]);
        busy_until[u.device][u.out] = start + (int64_t) ((double) u.size / (ggml_cuda_link_caps()[u.device] * 1e3));
        wait_us = busy_until[u.device][u.out] - ggml_time_us();
    }
    if (wait_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(wait_us));
    }
}
// Before a copy over a card's link (out = 1 the bytes leave the card, 0 they arrive), paired with ggml_cuda_link_end after it. nullptr: nothing queued (no cap on the card).
static ggml_cuda_link_use * ggml_cuda_link_begin(cudaStream_t stream, int device, int out, size_t size) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || ggml_cuda_link_caps()[device] <= 0.0) {
        return nullptr;
    }
    auto * u = new ggml_cuda_link_use{ device, out, size, 0 };
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const bool on_stream = cudaStreamIsCapturing(stream, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone;
    (void) cudaGetLastError();
    if (on_stream) {
        CUDA_CHECK(cudaLaunchHostFunc(stream, ggml_cuda_link_begin_cb, u));
        return u;
    }
#endif
    // shortcut: HIP/MUSA and a stream inside a graph capture wait here, on the queuing thread (it also holds back the kernels it queues next); upgrade if a capped run needs either
    GGML_UNUSED(stream);
    ggml_cuda_link_begin_cb(u);
    ggml_cuda_link_end_cb(u);
    return nullptr;
}
static void ggml_cuda_link_end(cudaStream_t stream, ggml_cuda_link_use * u) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (u) { CUDA_CHECK(cudaLaunchHostFunc(stream, ggml_cuda_link_end_cb, u)); }
#endif
    GGML_UNUSED(stream); GGML_UNUSED(u);
}
static ggml_cuda_link_use * ggml_cuda_h2d_pace(cudaStream_t stream, int device, size_t size) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) { g_h2d_bytes_fork[device].fetch_add(size, std::memory_order_relaxed); }
    return ggml_cuda_link_begin(stream, device, 0, size);
}

// fork, --moe ledger (pool_ledger.py --dma): a copy queued on a stream runs later, behind everything the stream already holds. Two host functions around it on that stream say when it
// really began and ended, and the pointer and length go with them, so what the pool did meanwhile can be checked against the bytes (user 2026-11-02: an old bug was a DMA still writing
// into bytes the KV had taken). The hook runs on CUDA's own thread, nothing in it calls CUDA. Off without a hook: no host function in the stream.
extern "C" {
    typedef void (*ggml_backend_dma_hook_t)(int device, const void * dst, size_t bytes, const char * who, int done);
    GGML_API ggml_backend_dma_hook_t ggml_backend_dma_hook_fork(void);
}
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct ggml_cuda_dma_rec { int device; const void * dst; size_t bytes; char who[96]; };
static void CUDART_CB ggml_cuda_dma_begin_cb(void * p) {
    const auto * r = (const ggml_cuda_dma_rec *) p;
    if (const auto hook = ggml_backend_dma_hook_fork()) { hook(r->device, r->dst, r->bytes, r->who, 0); }
}
static void CUDART_CB ggml_cuda_dma_end_cb(void * p) {
    const auto * r = (const ggml_cuda_dma_rec *) p;
    if (const auto hook = ggml_backend_dma_hook_fork()) { hook(r->device, r->dst, r->bytes, r->who, 1); }
    delete r;
}
#endif
// fork: the expert pools whose tail chunks can be CUDA's room (unmapped). A copy into an unmapped chunk is no GPU fault: the driver takes the address for
// host memory and writes it from the CPU, a segfault inside libcuda with no name (glm-i, mimo-i 2026-11-16). Every DMA checks here first and stops with its name.
static std::mutex g_room_mtx;   // the list and every room_mapped change
static std::vector<const ggml_backend_cuda_buffer_context *> g_room_bufs;
static bool ggml_cuda_room_hit(const void * p, size_t n, size_t * at) {
    std::lock_guard<std::mutex> lk(g_room_mtx);
    const uintptr_t a = (uintptr_t) p;
    for (const auto * c : g_room_bufs) {
        const uintptr_t b = (uintptr_t) c->dev_ptr, r0 = b + (c->vmm_size - c->room_max);
        if (a + n <= b || a >= b + c->vmm_size) { continue; }
        for (size_t i = a > b ? (a - b) / c->PIECE : 0; i < c->piece_mapped.size() && b + i * c->PIECE < a + n; ++i) {
            if (!c->piece_mapped[i]) { *at = (size_t) (a - b); return true; }
        }
        for (size_t i = 0; i < c->room_mapped.size(); ++i) {
            const uintptr_t c0 = r0 + i * c->vmm_gran;
            if (!c->room_mapped[i] && a < c0 + c->vmm_gran && a + n > c0) { *at = (size_t) (a - b); return true; }
        }
    }
    return false;
}
template <class Copy>
static void ggml_cuda_dma(cudaStream_t stream, int device, const void * dst, size_t bytes, const char * name, Copy && copy) {
    if (size_t at = 0; ggml_cuda_room_hit(dst, bytes, &at)) {
        GGML_ABORT("ggml_cuda: a copy of %zu bytes (%s) into CUDA's room of the expert pool on CUDA%d, %.3f MiB into the pool: those bytes are unmapped, given to "
                   "CUDA (whoever queued it missed the room's take)", bytes, name ? name : "?", device, at / 1048576.0);
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (const auto hook = ggml_backend_dma_hook_fork()) {
        auto * r = new ggml_cuda_dma_rec{ device, dst, bytes, {} };
        snprintf(r->who, sizeof(r->who), "%.48s queued %lld ptr %p", name ? name : "", (long long) ggml_time_us(), dst);
        // done 2: the queuing thread itself (the begin and end calls run on CUDA's callback thread): the ledger charges the copy to who queued it, so a graph's own
        // input copies and fills are told apart from another thread's writes into its bytes (pool_ledger.py --races, 2026-12-17)
        hook(device, dst, bytes, r->who, 2);
        CUDA_CHECK(cudaLaunchHostFunc(stream, ggml_cuda_dma_begin_cb, r));
        copy();
        CUDA_CHECK(cudaLaunchHostFunc(stream, ggml_cuda_dma_end_cb, r));
        return;
    }
#endif
    copy();
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#ifdef GGML_USE_HIP
    if (size >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, size,
                (const char *) data, size, size, 1, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    ggml_cuda_link_use * lu = ggml_cuda_h2d_pace(cudaStreamPerThread, ctx->device, size);
    ggml_cuda_dma(cudaStreamPerThread, ctx->device, (char *) tensor->data + offset, size, tensor->name, [&] {
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    });
    ggml_cuda_link_end(cudaStreamPerThread, lu);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#ifdef GGML_USE_HIP
    if (size*n_copies >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, stride_tensor,
                (const char *) data, stride_data, size, n_copies, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    ggml_cuda_link_use * lu = ggml_cuda_h2d_pace(cudaStreamPerThread, ctx->device, size * n_copies);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    ggml_cuda_link_end(cudaStreamPerThread, lu);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// fork: an entry batch (ggml_backend_tensor_get_n / set_n) as strided runs, one cudaMemcpy2DAsync each: entries of one size whose device and host addresses
// are each a fixed stride apart, as the KV state in the token-major layout is (one entry per cell, layer and K/V, the rows one record apart). 131072 entries of
// a 4096-cell OLMoE state, 512 MiB: one cudaMemcpyAsync each took 287 ms to load and the gather kernel 225 ms to save, one 2D copy a run 36 and 47 ms into
// pageable memory (2026-11-17, tests/test-state-file-fork.cpp). false, nothing copied: runs of fewer than 8 entries on average, the callers' own paths stay.
static bool ggml_cuda_copy_runs_2d(const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n, bool h2d) {
    auto dev  = [&](size_t i) { return (uintptr_t) tensors[i]->data + offsets[i]; };
    auto host = [&](size_t i) { return (uintptr_t) data[i]; };
    auto run  = [&](size_t i, size_t & sd, size_t & sh) -> size_t {   // entries from i in one run, sd / sh its device and host strides
        sd = sh = 0;
        if (i + 1 >= n || sizes[i] == 0 || sizes[i + 1] != sizes[i] || dev(i + 1) < dev(i) + sizes[i] || host(i + 1) < host(i) + sizes[i] ||
                dev(i + 1) - dev(i) > INT_MAX || host(i + 1) - host(i) > INT_MAX) {   // pitches at least the width, within a copy's pitch limit
            return 1;
        }
        sd = dev(i + 1) - dev(i);
        sh = host(i + 1) - host(i);
        size_t j = i + 2;
        while (j < n && sizes[j] == sizes[i] && dev(j) == dev(i) + (j - i)*sd && host(j) == host(i) + (j - i)*sh) { j++; }
        return j - i;
    };
    size_t runs = 0;
    for (size_t i = 0, k, sd, sh; i < n; i += k) { k = run(i, sd, sh); runs++; }
    if (runs * 8 > n) {
        return false;
    }
    for (size_t i = 0, k, sd, sh; i < n; i += k) {
        k = run(i, sd, sh);
        if (sizes[i] == 0) {
            continue;
        }
        void       * dst = (void *)       (h2d ? dev(i) : host(i));
        const void * src = (const void *) (h2d ? host(i) : dev(i));
        const cudaMemcpyKind kind = h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        if (k == 1) {
            CUDA_CHECK(cudaMemcpyAsync(dst, src, sizes[i], kind, cudaStreamPerThread));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(dst, h2d ? sd : sh, src, h2d ? sh : sd, sizes[i], k, kind, cudaStreamPerThread));
        }
    }
    return true;
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (ggml_cuda_copy_runs_2d(tensors, data, offsets, sizes, n_tensors, true)) {
        size_t bytes = 0;
        for (size_t i = 0; i < n_tensors; i++) { bytes += sizes[i]; }
        g_h2d_bytes_fork[ctx->device].fetch_add(bytes, std::memory_order_relaxed);   // fork: the loader's uploads count as link traffic too
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
        g_h2d_bytes_fork[ctx->device].fetch_add(sizes[i], std::memory_order_relaxed);   // fork: the loader's uploads count as link traffic too
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (ggml_cuda_copy_runs_2d(tensors, data, offsets, sizes, n_tensors, false)) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return;
    }
    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            // fork: on the card that holds the bytes. Queued while the other card is current, a copy inside the expert pool (VMM memory both cards may
            // access) ran through that card: 3.7 GB/s for 95 (the KV zone's move, 1.7 GB of MiMo's rows: 440 ms a card for 17, every build from 2026-11-16)
            ggml_cuda_set_device(dst_ctx->device);
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ctx->room_mapped.empty()) {
        CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    } else {
        // fork: a room buffer clears its mapped bytes only, the chunks CUDA holds are unmapped (Qwen3.8 IQ3_S room_tag_fix 2026-11-16: the pool took all the
        // free VRAM, its last chunks could not be backed, the clear at its creation ran over them: cudaMemsetAsync "invalid argument" at every start)
        std::lock_guard<std::mutex> lk(g_room_mtx);
        const size_t r0 = ctx->vmm_size - ctx->room_max, g = ctx->vmm_gran;
        size_t lo = 0, hi = r0;   // a run of mapped bytes: the main region, then the mapped chunks next to it
        auto flush = [&]() { hi = std::min(hi, buffer->size); if (hi > lo) { CUDA_CHECK(cudaMemsetAsync((char *) ctx->dev_ptr + lo, value, hi - lo, cudaStreamPerThread)); } };
        for (size_t i = 0; i < ctx->room_mapped.size(); ++i) {
            const size_t c0 = r0 + i * g;
            if (!ctx->room_mapped[i]) { continue; }
            if (c0 == hi) { hi = c0 + g; } else { flush(); lo = c0; hi = c0 + g; }
        }
        flush();
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

// fork: the card has ended all work given to it, what cudaFree waits for (the neutral name ggml_backend_fork_device_wait_fork; the Vulkan backend has its own): a pool that is
// made before the load asks before it hands a freed buffer's blocks out again (src/llama-moecache-fork.cpp, open_pool_give)
static void ggml_backend_cuda_device_wait_fork(int device) {
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ---- fork: the expert pool's room for CUDA's own memory ----------------------------------------------------------------------------------------------
// (user 2026-11-16: "alloc kernel mem from pool ... pool can expand and shrink as needed", "use tail".) The driver places what it loads on first use (kernel
// code, cuBLAS's kernels and workspace) itself; no API puts it into our buffer. So the pool buffer is built on VMM: one allocation for the most of it and
// the last room_max bytes in chunks of the granularity, which can be unmapped (their memory goes back to the driver, which takes what it needs) and mapped
// again. libllama keeps the experts it gives away there out of every use and sets the room at its sync points.
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static bool ggml_cuda_room_map(int device, CUdeviceptr at, size_t size) {   // fresh memory at `at`, readable by every card that reaches this one (false: none left)
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = ggml_cuda_get_physical_device(device);
    CUmemGenericAllocationHandle h;
    const bool sim_full = ggml_cuda_sim_full(device, size);
    std::shared_lock<std::shared_mutex> kmeasure_wait(g_kmeasure_mu);   // fork: not during the kernels' measure (ggml_cuda_kmeasure_fork)
    if (sim_full || cuMemCreate(&h, size, &prop, 0) != CUDA_SUCCESS) {
        return false;
    }
    const bool mapped = cuMemMap(at, size, 0, h, 0) == CUDA_SUCCESS;
    (void) cuMemRelease(h);   // the mapping keeps the memory; cuMemUnmap gives it back
    if (!mapped) {
        return false;
    }
    std::vector<CUmemAccessDesc> acc;
    const int phys = prop.location.id;
    bool seen[GGML_CUDA_MAX_DEVICES] = {};
    for (int id = 0; id < ggml_cuda_info().device_count; ++id) {
        const int q = ggml_cuda_get_physical_device(id);
        if (seen[q]) {
            continue;
        }
        if (q != phys) {   // a peer reads the pool directly (split modes): VMM memory is not peer-accessible until it is granted
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, q, phys) != cudaSuccess || !can) {
                (void) cudaGetLastError();
                continue;
            }
        }
        seen[q] = true;
        CUmemAccessDesc d = {};
        d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        d.location.id   = q;
        d.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        acc.push_back(d);
    }
    if (cuMemSetAccess(at, size, acc.data(), acc.size()) != CUDA_SUCCESS) {
        (void) cuMemUnmap(at, size);
        return false;
    }
    return true;
}

// the chunks: [vmm_size - room_max + i * vmm_gran, + vmm_gran), i = 0 .. room_mapped.size() - 1 (the last one at the very end of the buffer)
static CUdeviceptr ggml_cuda_room_chunk(const ggml_backend_cuda_buffer_context & c, size_t i) {
    return (CUdeviceptr) c.dev_ptr + (c.vmm_size - c.room_max) + i * c.vmm_gran;
}

static void ggml_cuda_room_free(ggml_backend_cuda_buffer_context & c) {
    { std::lock_guard<std::mutex> lk(g_room_mtx); g_room_bufs.erase(std::remove(g_room_bufs.begin(), g_room_bufs.end(), &c), g_room_bufs.end()); }
    ggml_cuda_set_device(c.device);
    (void) cudaDeviceSynchronize();
    for (size_t i = 0; i < c.room_mapped.size(); ++i) {
        if (c.room_mapped[i]) { (void) cuMemUnmap(ggml_cuda_room_chunk(c, i), c.vmm_gran); }
    }
    for (size_t i = 0; i < c.piece_mapped.size(); ++i) {
        if (c.piece_mapped[i]) { (void) cuMemUnmap((CUdeviceptr) c.dev_ptr + i * c.PIECE, c.piece_bytes(i)); }
    }
    (void) cuMemAddressFree((CUdeviceptr) c.dev_ptr, c.vmm_size);
}

// a pool buffer of `size` bytes whose last *room_max bytes (rounded down to the granularity, written back; *vsize: the bytes of address space it spans,
// the room is counted from there) can become CUDA's room; nullptr: no VMM on this card (the caller allocates a plain buffer)
static ggml_backend_buffer_t ggml_backend_cuda_room_buffer_fork(ggml_backend_buffer_type_t buft, size_t size, size_t * room_max, size_t * gran, size_t * vsize) {
    if (buft == nullptr || buft->iface.alloc_buffer != ggml_backend_cuda_buffer_type_alloc_buffer || room_max == nullptr) {
        return nullptr;
    }
    const int device = ((ggml_backend_cuda_buffer_type_context *) buft->context)->device;
    const size_t g = ggml_cuda_info().devices[device].vmm_granularity;
    if (!ggml_cuda_info().devices[device].vmm || g == 0) {
        return nullptr;
    }
    if (size == 0) {   // a question only: can this card's pool give CUDA its room (VMM)
        if (gran) { *gran = g; }
        return nullptr;
    }
    ggml_cuda_set_device(device);
    const size_t vsz = (size + g - 1) / g * g;
    const size_t rmx = std::min(vsz, *room_max / g * g);
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, vsz, 0, 0, 0) != CUDA_SUCCESS) {
        return nullptr;
    }
    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(device, (void *) va);
    ctx->vmm_size = vsz;
    ctx->vmm_gran = g;
    ctx->room_max = rmx;
    ctx->room_mapped.assign(rmx / g, 0);
    ctx->piece_mapped.assign((vsz - rmx + ctx->PIECE - 1) / ctx->PIECE, 0);
    bool ok = true;
    for (size_t i = 0; ok && i < ctx->piece_mapped.size(); ++i) { ctx->piece_mapped[i] = ok = ggml_cuda_room_map(device, va + i * ctx->PIECE, ctx->piece_bytes(i)); }
    // the chunks from the lowest up: one the driver cannot back (VRAM taken since the sizing) leaves it and those above it unmapped, CUDA's room from the start
    // (the caller marks their blocks), never a pool lost for a few MiB
    for (size_t i = 0; ok && i < ctx->room_mapped.size(); ++i) {
        if (!ggml_cuda_room_map(device, ggml_cuda_room_chunk(*ctx, i), g)) {
            break;
        }
        ctx->room_mapped[i] = 1;
    }
    if (!ok) {
        for (size_t i = 0; i < ctx->piece_mapped.size(); ++i) { if (ctx->piece_mapped[i]) { (void) cuMemUnmap(va + i * ctx->PIECE, ctx->piece_bytes(i)); } }
        (void) cuMemAddressFree(va, vsz);
        ctx->vmm_size = 0;
        ctx->dev_ptr  = nullptr;
        delete ctx;   // vmm_size 0, dev_ptr null: cudaFree(nullptr) is a no-op
        (void) cudaGetLastError();
        return nullptr;
    }
    size_t r = 0;
    while (r < ctx->room_mapped.size() && !ctx->room_mapped[ctx->room_mapped.size() - 1 - r]) { ++r; }
    ctx->room = r * g;   // what ggml_backend_cuda_set_room_fork reports from now on
    { std::lock_guard<std::mutex> lk(g_room_mtx); g_room_bufs.push_back(ctx); }
    *room_max = rmx;
    if (gran)  { *gran  = g; }
    if (vsize) { *vsize = vsz; }
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

#endif

#if defined(_WIN32)
#if !defined(_WINDOWS_)   // the HIP build has <windows.h> already (its rocBLAS lookup above), whose declaration this one conflicts with
extern "C" __declspec(dllimport) unsigned long __stdcall GetModuleFileNameA(void * module, char * name, unsigned long size);
#endif
#else
#include <unistd.h>
#endif
// fork: CUDA's own memory if every kernel of this build were loaded on a card (user 2026-11-16: "calc max len of this volatile area at start ... alloc/free",
// "dont store calc. new cuda will need different kind of mem"). Measured inside this process (user 2026-12-20: "i never authorized that", of the two probe
// processes of this program that measured it until then; on W10's embedded kernels they took 64 s of the start): on each card a context of its own loads
// every image the runtime got (kfile-fork.cpp keeps them) and then their kernels, reading the card between the steps; destroying it gives everything back.
// Measured at every start, never stored. While it runs, this program's device allocations and free-memory reads wait (g_kmeasure_mu): the context holds
// every kernel for a moment, which the loader's split by free memory must not see, and an allocation beside it would count as kernels. Another program's
// allocation: Linux reads this process's own VRAM (NVML), which it does not move; without NVML (Windows) the card's used memory, so a measure there counts
// only when the next one agrees with it (kmeasure_agree_fork). libllama starts it at the placement decision, before the loader pins. 0: not measured.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
extern "C" const void * ggml_kf_image_fork(size_t i, size_t * n_names, const char * const ** names);

// this process's own VRAM on the card (NVML, *own true), else the card's used memory (*own false); -1: neither readable
static long long ggml_cuda_used_fork(CUdevice dev, bool * own) {
    *own = false;
#if defined(__linux__)
    static int (*nv_bus)(const char *, void **) = nullptr;
    static int (*nv_proc)(void *, unsigned *, void *) = nullptr;
    static std::once_flag once;
    std::call_once(once, [] {
        void * nv = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        auto nv_init = nv ? (int (*)()) dlsym(nv, "nvmlInit_v2") : nullptr;
        if (nv_init && nv_init() == 0) {
            nv_bus  = (int (*)(const char *, void **)) dlsym(nv, "nvmlDeviceGetHandleByPciBusId_v2");
            nv_proc = (int (*)(void *, unsigned *, void *)) dlsym(nv, "nvmlDeviceGetComputeRunningProcesses_v3");
        }
    });
    char bus[32];
    void * h = nullptr;
    struct { unsigned pid; unsigned long long used; unsigned gi, ci; } p[64];   // nvmlProcessInfo_t
    unsigned np = 64;
    if (nv_bus && nv_proc && cuDeviceGetPCIBusId(bus, sizeof(bus), dev) == CUDA_SUCCESS && nv_bus(bus, &h) == 0 && nv_proc(h, &np, p) == 0) {
        for (unsigned i = 0; i < np && i < 64; ++i) {
            if (p[i].pid == (unsigned) getpid() && p[i].used != ~0ull) { *own = true; return (long long) p[i].used; }
        }
    }
#endif
    size_t f = 0, t = 0;
    return cuMemGetInfo(&f, &t) == CUDA_SUCCESS ? (long long) (t - f) : -1;
}

// one measure on a card, in a context of its own: u[0] the context alone, u[1] every image loaded (lazily: no kernel yet), u[2] the flash-attention
// instances of spec loaded too (fa_set_has_fork; nullptr: none), u[3] every kernel, with only: all but the flash-attention instances outside spec. false: a step failed
static bool ggml_cuda_kmeasure_once_fork(int device, const char * spec, long long u[4], bool * own, bool only) {
    CUdevice  dev;
    CUcontext ctx = nullptr;
#if CUDART_VERSION >= 13000
    const auto ctx_create = [&]() { return cuCtxCreate(&ctx, nullptr, 0, dev); };
#else   // CUDA 12 (the Volta kernels' toolkit): no parameter for the context's options
    const auto ctx_create = [&]() { return cuCtxCreate(&ctx, 0, dev); };
#endif
    if (cuDeviceGet(&dev, ggml_cuda_get_physical_device(device)) != CUDA_SUCCESS || ctx_create() != CUDA_SUCCESS) {
        return false;
    }
    struct img { CUmodule m; size_t n; const char * const * names; };
    std::vector<img> ms;
    bool ok = (u[0] = ggml_cuda_used_fork(dev, own)) >= 0;
    size_t n = 0;
    const char * const * names = nullptr;
    for (size_t i = 0; ok; ++i) {
        const void * im = ggml_kf_image_fork(i, &n, &names);
        if (!im) { break; }
        CUmodule m;
        if (cuModuleLoadFatBinary(&m, im) == CUDA_SUCCESS) { ms.push_back({ m, n, names }); }   // no code for this card: none of its kernels runs here
    }
    auto load = [&](bool in_set) {   // under lazy loading cuFuncLoad loads one kernel
        for (const img & x : ms) {
            for (size_t k = 0; k < x.n; ++k) {
                int dk, dv, tk, tv;
                const bool fa = spec && fa_kernel_key_fork(x.names[k], dk, dv, tk, tv), has = fa && fa_set_has_fork(spec, dk, dv, tk, tv);
                if (has != in_set || (only && fa && !has)) { continue; }
                CUfunction f;
                if (cuModuleGetFunction(&f, x.m, x.names[k]) == CUDA_SUCCESS) { (void) cuFuncLoad(f); }
            }
        }
    };
    ok = ok && (u[1] = ggml_cuda_used_fork(dev, own)) >= 0;
    if (ok) { load(true);  ok = (u[2] = ggml_cuda_used_fork(dev, own)) >= 0; }
    if (ok) { load(false); ok = (u[3] = ggml_cuda_used_fork(dev, own)) >= 0; }
    cuCtxDestroy(ctx);
    return ok && !ms.empty();
}
#endif

// what the kernels take on every card: all[q] every kernel, fa[q] the flash-attention instances of spec; ok[q] false: not measured (HIP, MUSA: not yet).
// The cards at once, a thread each (a thread's context stack starts empty, the caller's stays as it was), while this program's allocations and
// free-memory reads wait; *ms: the whole measure
static void ggml_cuda_kmeasure_fork(const char * spec, size_t * all, size_t * fa, bool * ok, double * ms, bool only = false) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int q = 0; q < GGML_CUDA_MAX_DEVICES; ++q) { ok[q] = false; }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    std::unique_lock<std::shared_mutex> lk(g_kmeasure_mu);
    std::vector<std::thread> th;
    for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
        const int q = ggml_cuda_get_physical_device(d);
        th.emplace_back([=] {
            size_t pa = 0, pf = 0;
            for (int i = 0; i < 6 && !ok[q]; ++i) {   // without NVML until two in a row agree
                long long u[4];
                bool own = false;
                if (!ggml_cuda_kmeasure_once_fork(q, spec, u, &own, only)) { return; }
                const size_t a = (size_t) std::max(0LL, u[3] - u[0]), f = (size_t) std::max(0LL, u[2] - u[1]);
                ok[q]  = own || (i > 0 && kmeasure_agree_fork(a, pa) && kmeasure_agree_fork(f, pf));
                all[q] = own ? a : std::max(a, pa);
                fa[q]  = own ? f : std::max(f, pf);
                pa = a; pf = f;
            }
        });
    }
    for (std::thread & t : th) { t.join(); }
#else
    (void) spec; (void) all; (void) fa; (void) only;
#endif
    *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static size_t g_fa_all_fork[GGML_CUDA_MAX_DEVICES] = {};   // every flash-attention instance loaded lazily on the card (ggml_backend_cuda_kernels_bytes_fork), 0: not measured

static std::atomic<bool> g_kall_asked_fork{false};   // the measure of every kernel runs or ran
static size_t ggml_backend_cuda_kernels_bytes_fork(int device) {
    g_kall_asked_fork = true;
    static std::once_flag once;
    static size_t bytes[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once, [] {
        bool ok[GGML_CUDA_MAX_DEVICES];
        double ms = 0.0;
        // the flash-attention instances measured apart, so a run that can call only some of them (ggml_backend_cuda_kernels_bytes_set_fork) counts those
        ggml_cuda_kmeasure_fork("all", bytes, g_fa_all_fork, ok, &ms);
        for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
            const int q = ggml_cuda_get_physical_device(d);
            if (ok[q]) {
                GGML_LOG_WARN("ggml_cuda: every kernel of this build loaded on CUDA%d takes %.0f MiB, flash attention %.0f MiB of it (measured in a context of its own, %.0f ms)\n",
                        d, bytes[q] / 1048576.0, g_fa_all_fork[q] / 1048576.0, ms);
            } else {
                bytes[q] = 0; g_fa_all_fork[q] = 0;
                GGML_LOG_WARN("ggml_cuda: what the kernels take on CUDA%d is not measured (%.0f ms): no tail area for them\n", d, ms);
            }
        }
    });
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return 0;
    }
    return bytes[ggml_cuda_get_physical_device(device)];
}

// fork: CUDA's own memory with the kernels this run can call: every kernel but the flash-attention instances outside spec (fa_set_has_fork, the K/V type
// pairs and head sizes of the run's caches; the caller passes "all" when another model can run beside it). A second measure loads only the set's
// instances; fa_kernels_bytes_fork takes them in place of all instances. Without the measures: every kernel (ggml_backend_cuda_kernels_bytes_fork).
// The first call's spec stands for the process.
static size_t ggml_backend_cuda_kernels_bytes_set_fork(int device, const char * spec) {
    // nobody asked for every kernel yet: one measure of this run's own (a picture's start waited 5.3 s for two, each with all 708 MiB, and used 222 of them, 2026-12-27)
    static std::once_flag once_own;
    static size_t own_b[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once_own, [spec] {
        if (!spec || strcmp(spec, "all") == 0 || g_kall_asked_fork) { return; }
        size_t a[GGML_CUDA_MAX_DEVICES] = {}, f[GGML_CUDA_MAX_DEVICES] = {};
        bool   got[GGML_CUDA_MAX_DEVICES];
        double ms = 0.0;
        ggml_cuda_kmeasure_fork(spec, a, f, got, &ms, true);
        for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
            const int q = ggml_cuda_get_physical_device(d);
            if (!got[q]) { continue; }
            own_b[q] = a[q];
            GGML_LOG_WARN("ggml_cuda: the kernels this run can call on CUDA%d take %.0f MiB, flash attention %.0f of them (instances %s; %.0f ms)\n", d, a[q] / 1048576.0, f[q] / 1048576.0, spec, ms);
        }
    });
    if (device >= 0 && device < ggml_cuda_info().device_count && own_b[ggml_cuda_get_physical_device(device)] > 0) { return own_b[ggml_cuda_get_physical_device(device)]; }
    const size_t all = ggml_backend_cuda_kernels_bytes_fork(device);
    static std::once_flag once;
    static size_t set_b[GGML_CUDA_MAX_DEVICES] = {};
    static bool   ok[GGML_CUDA_MAX_DEVICES] = {};
    static std::string spec0;
    std::call_once(once, [spec] {
        spec0 = spec ? spec : "all";
        if (spec0 == "all") { return; }
        size_t a[GGML_CUDA_MAX_DEVICES] = {};
        bool   got[GGML_CUDA_MAX_DEVICES];
        double ms = 0.0;
        ggml_cuda_kmeasure_fork(spec0.c_str(), a, set_b, got, &ms);
        for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
            const int q = ggml_cuda_get_physical_device(d);
            if (g_fa_all_fork[q] == 0 || !got[q]) { continue; }
            ok[q] = true;
            GGML_LOG_WARN("ggml_cuda: the kernels this run can call on CUDA%d take %.0f MiB: flash attention %.0f of %.0f MiB (instances %s), the rest %.0f MiB (%.0f ms)\n", d,
                    fa_kernels_bytes_fork(ggml_backend_cuda_kernels_bytes_fork(d), g_fa_all_fork[q], set_b[q]) / 1048576.0, set_b[q] / 1048576.0, g_fa_all_fork[q] / 1048576.0,
                    spec0.c_str(), (ggml_backend_cuda_kernels_bytes_fork(d) - std::min(ggml_backend_cuda_kernels_bytes_fork(d), g_fa_all_fork[q])) / 1048576.0, ms);
        }
    });
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return 0;
    }
    const int q = ggml_cuda_get_physical_device(device);
    return ok[q] ? fa_kernels_bytes_fork(all, g_fa_all_fork[q], set_b[q]) : all;
}

static void ggml_backend_cuda_graphs_trim_on_fork(ggml_backend_buffer_t buf) {
    g_cuda_trim_on_fork[((ggml_backend_cuda_buffer_context *) buf->context)->device] = true;
}

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// CUDA's room: the last `room` bytes of the buffer's address space unmapped (whole chunks inside them only, at most room_max). Shrinking maps chunks again
// from the lowest one up, so a chunk the driver keeps leaves the room one piece at the end. Returns the room in effect (bytes unmapped at the end),
// SIZE_MAX for a buffer that has none. Waits for the card before it unmaps: nothing may still use the bytes that change hands (the caller has taken them
// out of every use).
static size_t ggml_backend_cuda_set_room_fork(ggml_backend_buffer_t buf, size_t room) {
    if (buf == nullptr || buf->iface.free_buffer != ggml_backend_cuda_buffer_free_buffer) {
        return SIZE_MAX;
    }
    ggml_backend_cuda_buffer_context * c = (ggml_backend_cuda_buffer_context *) buf->context;
    if (c->vmm_size == 0) {
        return SIZE_MAX;
    }
    g_cuda_room_on_fork[c->device] = true;
    const size_t g = c->vmm_gran, n = c->room_mapped.size();
    const size_t k = std::min(n, room / g);   // chunks [n - k, n) unmapped
    ggml_cuda_set_device(c->device);
    bool synced = false;
    for (size_t i = n - k; i < n; ++i) {
        if (!c->room_mapped[i]) {
            continue;
        }
        if (!synced) { CUDA_CHECK(cudaDeviceSynchronize()); synced = true; }
        { std::lock_guard<std::mutex> lk(g_room_mtx); c->room_mapped[i] = 0; }   // the copy check sees it gone before it is
        CU_CHECK(cuMemUnmap(ggml_cuda_room_chunk(*c, i), g));
    }
    for (size_t i = 0; i < n - k; ++i) {
        if (c->room_mapped[i]) {
            continue;
        }
        if (!ggml_cuda_room_map(c->device, ggml_cuda_room_chunk(*c, i), g)) {
            break;
        }
        std::lock_guard<std::mutex> lk(g_room_mtx);
        c->room_mapped[i] = 1;
    }
    size_t r = 0;
    while (r < n && !c->room_mapped[n - 1 - r]) { ++r; }
    c->room = r * g;
    return c->room;
}
// the pieces before the room: want[i] 1 = mapped, 0 = given back to the driver; written back as it is then (the driver can have no memory for one). Returns their number, n 0: a
// question only. *piece: their bytes. Nobody uses the bytes of a piece that goes: the caller waited for the card
static size_t ggml_backend_cuda_pieces_fork(ggml_backend_buffer_t buf, uint8_t * want, size_t n, size_t * piece) {
    if (buf == nullptr || buf->iface.free_buffer != ggml_backend_cuda_buffer_free_buffer) { return 0; }
    auto * c = (ggml_backend_cuda_buffer_context *) buf->context;
    if (c->vmm_size == 0) { return 0; }
    *piece = c->PIECE;
    ggml_cuda_set_device(c->device);
    size_t free = 0, total = 0;
    if (std::find(c->piece_mapped.begin(), c->piece_mapped.end(), 0) == c->piece_mapped.end()) { CUDA_CHECK(cudaMemGetInfo(&c->driver_free, &total)); }
    for (const bool map : { false, true }) { // first what goes: it makes room
        for (size_t i = 0; i < std::min(n, c->piece_mapped.size()); ++i) {
            if ((want[i] != 0) != map || (c->piece_mapped[i] != 0) == map) { continue; }
            const CUdeviceptr at = (CUdeviceptr) c->dev_ptr + i * c->PIECE;
            if (map) { CUDA_CHECK(cudaMemGetInfo(&free, &total)); }
            if (map && (free < c->driver_free + c->piece_bytes(i) || !ggml_cuda_room_map(c->device, at, c->piece_bytes(i)))) { want[i] = 0; continue; }
            { std::lock_guard<std::mutex> lk(g_room_mtx); c->piece_mapped[i] = map; }
            if (!map) { CU_CHECK(cuMemUnmap(at, c->piece_bytes(i))); }
        }
    }
    return c->piece_mapped.size();
}
#else
static void ggml_cuda_room_free(ggml_backend_cuda_buffer_context & c) { GGML_UNUSED(c); }
static size_t ggml_backend_cuda_pieces_fork(ggml_backend_buffer_t, uint8_t *, size_t, size_t *) { return 0; }
static ggml_backend_buffer_t ggml_backend_cuda_room_buffer_fork(ggml_backend_buffer_type_t buft, size_t size, size_t * room_max, size_t * gran, size_t * vsize) {
    GGML_UNUSED(buft); GGML_UNUSED(size); GGML_UNUSED(room_max); GGML_UNUSED(gran); GGML_UNUSED(vsize);
    return nullptr;
}
static size_t ggml_backend_cuda_set_room_fork(ggml_backend_buffer_t buf, size_t room) { GGML_UNUSED(buf); GGML_UNUSED(room); return SIZE_MAX; }
#endif

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
// fork: a token of the joint device as recorded CUDA graphs, merges included (ggml_backend_cuda_comm_graphs_fork)
struct ggml_cuda_comm_rec_fork {
    uint64_t     uid = 0;                               // the joint graph it was made for, 0: none
    const void * scratch[GGML_CUDA_MAX_DEVICES] = {};   // the scratch region its kernels use (ggml_cuda_scratch_now_fork)
    size_t       scratch_cap[GGML_CUDA_MAX_DEVICES] = {};
#ifdef USE_CUDA_GRAPH
    std::vector<cudaGraphExec_t> chunks[GGML_CUDA_MAX_DEVICES];   // none: this graph runs piece by piece
#endif
};

struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;
    ggml_cuda_comm_rec_fork     rec;

    // fork: the recording's graphs, once the cards are done with them
    void rec_drop() {
#ifdef USE_CUDA_GRAPH
        for (size_t j = 0; j < backends.size(); ++j) {
            if (rec.chunks[j].empty()) { continue; }
            ggml_cuda_set_device(dev_ids[j]);
            CUDA_CHECK(cudaStreamSynchronize(static_cast<ggml_backend_cuda_context *>(backends[j]->context)->stream()));
            for (cudaGraphExec_t x : rec.chunks[j]) { CUDA_CHECK(cudaGraphExecDestroy(x)); }
            rec.chunks[j].clear();
        }
#endif
        rec.uid = 0;
    }

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
        rec_drop();
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. F32 tensors are reduced as FP32 if they are small and as BF16 if they are large
// (bandwidth-bound), then converted back to FP32. F16 and BF16 tensors are reduced in their own type.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const ggml_type type = tensors[0]->type;

    ncclDataType_t nccl_type;
    switch (type) {
        case GGML_TYPE_F32:  nccl_type = ncclFloat;    break;
        case GGML_TYPE_F16:  nccl_type = ncclHalf;     break;
        case GGML_TYPE_BF16: nccl_type = ncclBfloat16; break;
        default:
            return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(tensors[i]->type == type);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For F16/BF16 tensors and for small F32 tensors, simply reduce them in their own type.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    const bool small = (n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144);
    if (type != GGML_TYPE_F32 || small) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, nccl_type, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large F32 tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
    }   // fork: of any size, the kernels take the elements behind the last 16 bytes one by one: Wan's odd number of token rows stopped here (2026-12-27)

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

// fork: pinned host memory lies in the RAM pool's range (ggml-malloc-track-fork.cpp; user 2026-12-28: nothing outside the pools), an area a buffer, registered with
// the driver as one piece: a copy across two registrations fails with "invalid argument"
extern "C" void * ggml_pheap_area_map_fork(size_t bytes, size_t align, size_t used);
extern "C" bool   ggml_pheap_area_unmap_fork(void * p);
extern "C" void   ggml_pheap_areas_fork(size_t * now, size_t * most);
extern "C" void   ggml_pheap_stats_fork(size_t * heap, size_t * used, size_t * fallback_n, size_t * fallback_b);
#ifdef __linux__
static void ggml_cuda_area_say(void) {   // the harness compares it with what the process holds (fork/poolcheck.py)
    size_t now, most, heap, used, fn, fb;
    ggml_pheap_areas_fork(&now, &most);
    ggml_pheap_stats_fork(&heap, &used, &fn, &fb);
    GGML_LOG_WARN("ram pool: %.1f MiB of pinned buffers, %.1f MiB of heap\n", now / 1048576.0, heap / 1048576.0);
}
static void * ggml_cuda_area_map(size_t bytes, size_t align, size_t used) {
    void * p = ggml_pheap_area_map_fork(bytes, align, used);
    if (p && used >= (size_t) 16 << 20) { ggml_cuda_area_say(); }
    return p;
}
static void ggml_cuda_area_unmap(void * p) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) { ggml_cuda_area_say(); }   // the first buffer to go: the most the pool held before it
    GGML_ASSERT(ggml_pheap_area_unmap_fork(p));
}
#endif
static std::mutex g_cuda_pin_area_mu;
static std::unordered_set<void *> g_cuda_pin_areas;   // of ggml_cuda_pin_area
static void * ggml_cuda_pin_area(size_t size) {
#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    void * p = ggml_cuda_area_map(size, size >= (size_t) 2 << 20 ? (size_t) 2 << 20 : 4096, size);
    if (!p) { return nullptr; }
    const size_t n = GGML_PAD(size, (size_t) 4096);
    // not filled first: the register faults the pages in and pins them in one step, outside the kernel's movable blocks
    if (cudaHostRegister(p, n, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        ggml_cuda_area_unmap(p);
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_cuda_pin_area_mu);
    g_cuda_pin_areas.insert(p);
    return p;
#else
    GGML_UNUSED(size);
    return nullptr;
#endif
}
// ggml-malloc-track-fork.cpp (no header edit): the ledger of memory outside the RAM pool (ggml-outside-fork.h) is told what no hook sees
GGML_FORK_API void ggml_pheap_outside_note_fork(void * p, size_t bytes);   // the driver's pinned pages; bytes 0: freed
GGML_FORK_API void ggml_pheap_lent_fork(bool on);                          // this thread's next allocations were asked of the RAM pool first
GGML_FORK_API bool ggml_backend_host_ask_fork(size_t size);               // ggml-backend.cpp: the RAM pool gives a kept allocation's bytes first
GGML_FORK_API bool ggml_backend_host_ask_pinned_fork(size_t size, size_t * gave);   // the same for memory the driver maps (marked whatever the size)
GGML_FORK_API size_t ggml_backend_host_over_floor_fork(void);   // ggml-backend.cpp: RAM available over the floor (SIZE_MAX: nobody tracks it)
// fork: mapped pinned host memory outside any buffer (a bell, a ring, a request slot, a staging block): the one place cudaHostAlloc is called for it. The RAM
// pool is asked for its bytes first (the part the RAM over the floor does not cover) and the driver's mapping counts inside the pool's account whatever its
// size (bug-log 40: each such site had a reason of its own to pass the pool by, "small" or "fixed by the cards", and the driver maps 2 MiB for a record of
// 40 bytes: 14 bells were 27 MiB outside the account). A caller that asked already (the mark is on) is not asked twice. *pool_gave: may be NULL
cudaError_t ggml_cuda_host_alloc_mapped_fork(void ** p, size_t bytes, size_t * pool_gave) {
    const bool asked = ggml_backend_host_ask_pinned_fork(bytes, pool_gave);
    const cudaError_t err = cudaHostAlloc(p, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (asked) { ggml_pheap_lent_fork(false); }
    return err;
}
static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
#ifdef __linux__
    {
        std::lock_guard<std::mutex> lk(g_cuda_pin_area_mu);
        if (g_cuda_pin_areas.erase(buffer->context)) {
            CUDA_CHECK(cudaHostUnregister(buffer->context));
            ggml_cuda_area_unmap(buffer->context);
            return;
        }
    }
#endif
    ggml_pheap_outside_note_fork(buffer->context, 0);
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

// Set once a big pin was refused in this process (ggml_cuda_register_chunked): every later pin of 1 GiB or more takes pageable memory at once;
// cudaMallocHost pins the same way, so it is skipped too.
static std::atomic<bool> g_cuda_pin_gave_up{false};

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled() || (size >= (1ull << 30) && g_cuda_pin_gave_up.load())) {
        return nullptr;
    }

    if (void * area = ggml_cuda_pin_area(size)) { return area; }
    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }
    ggml_pheap_outside_note_fork(ptr, size);   // the driver's pinned pages: no mmap hook sees them (ggml-outside-fork.h)

    return ptr;
}

#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// cudaMallocHost pins at ~1.3 GiB/s (a 100 GiB model: ~70 s); anonymous memory + cudaHostRegister pins ~2x faster
// (2 GiB/s). Used for big buffers (model weights kept in RAM). Backed by transparent huge pages and populated by a
// pool of threads before the register it pins ~3.5x faster again (up to 48 GiB: 6.7-7.4 GiB/s), but only while the
// kernel has free 2 MiB blocks: past them every huge page needs compaction (0.4 GiB/s, 64 GiB took more than 5 minutes
// on a machine with 120 GB free). So the first part, as large as the free 2 MiB blocks in /proc/buddyinfo (with a
// margin), uses huge pages and the rest 4 KiB pages: 100 GiB in 35 s instead of 50 s (60 GiB huge, 40 GiB small).
// Free blocks come back with `echo 1 > /proc/sys/vm/compact_memory` or vm.compaction_proactiveness=100. An administrator can
// reserve huge pages (vm.nr_hugepages=N or boot hugepages=N, server setup): those are used first, the hybrid covers the rest.
static size_t ggml_cuda_free_huge_bytes() {
    FILE * f = fopen("/proc/buddyinfo", "r");
    if (!f) {
        return 0;
    }
    const long   page  = sysconf(_SC_PAGESIZE);
    int          order = 0; // order of a 2 MiB block
    while ((page << order) < (2l << 20)) { order++; }
    size_t total = 0;
    char   line[512];
    while (fgets(line, sizeof(line), f)) {
        int used = 0;
        if (sscanf(line, "Node %*d, zone %*s%n", &used) < 0 || used == 0) { continue; }
        char * p = line + used;
        for (int o = 0; o <= 16; o++) {
            char * e = nullptr;
            const unsigned long long c = strtoull(p, &e, 10);
            if (e == p) { break; }
            if (o >= order) { total += (size_t) c << o; }
            p = e;
        }
    }
    fclose(f);
    return total * (size_t) page;
}

// Free pages of the administrator's reserved huge-page pool (sudo sh -c 'echo N > /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages',
// or the 2048kB pool), in bytes. 1 GiB pages allocated at runtime come from ordinary memory (no hugetlb_cma: pages inside a CMA area cannot be
// pinned long term, so cudaHostRegister fails on them with "invalid argument"): 40 GiB pin in 5.3 s (7.6 GiB/s) on the test machine.
static size_t ggml_cuda_free_reserved_huge_bytes(size_t page) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/kernel/mm/hugepages/hugepages-%zukB/free_hugepages", page >> 10);
    FILE * f = fopen(path, "r");
    if (!f) {
        return 0;
    }
    unsigned long long n = 0;
    if (fscanf(f, "%llu", &n) != 1) { n = 0; }
    fclose(f);
    return (size_t) n * page;
}

#if defined(__linux__)
// LLAMA_HELPER_CPUS (a cpu list "0-7,16-23", set by common from a user CPU mask -C): helper threads (loader, populate, probe, uploads) stay on those
// cores and their SMT siblings, so a user's single-die / physical-core placement is not widened to the whole machine
static const cpu_set_t * helper_cpu_set() {
    static const cpu_set_t cs = [] {
        cpu_set_t c;
        CPU_ZERO(&c);
        if (const char * e = getenv("LLAMA_HELPER_CPUS")) {
            for (const char * p = e; *p; ) {
                char * end = nullptr;
                const long a = strtol(p, &end, 10);
                if (end == p) { break; }
                long b = a;
                if (*end == '-') { p = end + 1; b = strtol(p, &end, 10); }
                for (long i = a; i <= b && i < CPU_SETSIZE; ++i) { CPU_SET((int) i, &c); }
                p = *end == ',' ? end + 1 : end;
                if (end == p && *end != ',') { break; }
            }
        }
        return c;
    }();
    return CPU_COUNT(&cs) > 0 ? &cs : nullptr;
}
static void apply_helper_cpus() {
    if (const cpu_set_t * cs = helper_cpu_set()) { pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), cs); }
}
#else
static void apply_helper_cpus() {}
#endif

// Fills n bytes at p with pages from 16 threads, so the register that follows finds them present (it pins several times faster than when it faults them in
// itself). lock: anonymous pages, which kswapd can swap out before the register pins them (zram takes fresh zero pages for free); the register then swaps
// them back in under reclaim throttling, for minutes (2026-11-03, GLM and MiMo). So each thread populates its part with mlock (populated and locked in one
// step; ggml_cuda_register_chunked unlocks after the register), and where mlock is refused (RLIMIT_MEMLOCK: 8 MiB under systemd's default) it populates
// nothing: the register then faults and pins page by page, slower but with no page that can leave in between. Returns the bytes populated.
static size_t ggml_cuda_populate(char * p, size_t n, bool lock) {
    const size_t nt = 16, ch = ((n / nt) + 4095) & ~(size_t) 4095;
    std::atomic<size_t> done{0};
    std::vector<std::thread> th;
    for (size_t i = 0; i < nt && i * ch < n; i++) {
        th.emplace_back([=, &done] {
            apply_helper_cpus();
            const size_t len = std::min(ch, n - i * ch);
            if (lock ? mlock(p + i * ch, len) == 0 : madvise(p + i * ch, len, 23 /* MADV_POPULATE_WRITE */) == 0) { done += len; }
        });
    }
    for (auto & t : th) { t.join(); }
    return done;
}

// The range is registered in chunks by a background thread while the loader reads the weights into it (reading into populated memory
// does not need the pages pinned); the first chunk is registered synchronously so a failing registration still falls back to cudaMallocHost.
struct ggml_cuda_reg_state {
    char *              base  = nullptr;
    size_t              size  = 0;
    size_t              chunk = 0;
    std::atomic<size_t> done{0};  // bytes registered, in whole chunks from the start
    std::thread         th;
    // weights cache in a hugetlbfs file (GGML_CUDA_HUGEFS): the pages outlive the process, a later load maps the file and skips the read
    int                 fd        = -1;
    bool                warm      = false;  // the file was complete when mapped: the contents are valid
    bool                committed = false;
    size_t              map_len   = 0;
    std::string         fin, part;
};
static std::mutex g_cuda_reg_mtx;
static std::map<void *, std::unique_ptr<ggml_cuda_reg_state>> g_cuda_reg;
// fork: the loader's host weights pinned after its reads (llama-model.cpp, load_tensors; ggml_backend_cuda_pin_defer). Populating a buffer and pinning it before
// the reads cost GLM 3.0's 100.5 GiB 49 s to ready; read first (the O_DIRECT read faults the pages in at the drive's speed) and pinned per buffer after,
// the PC1 bench did 90 GiB in 16.8 s against 27.3 s. One registration per buffer, as before: a copy never straddles two.
// 1: the loader allocates its weights; 2: they are allocated, what comes now (the contexts' graph buffers) is deferred too, but holds no weights
static std::atomic<int> g_cuda_pin_defer{0};
struct ggml_cuda_deferred_buf { char * p; size_t n; bool onfault; bool weights; };   // onfault: its pages are locked as they fault in (mlock2 MLOCK_ONFAULT)
static std::vector<ggml_cuda_deferred_buf> g_cuda_deferred;   // under g_cuda_reg_mtx

// fork: host bytes handed out whose pin has not happened yet (deferred until the loader's reads into them end, or registered in chunks behind them): each
// GiB will take page tables on every card, which the expert pool's sizing leaves free (poolx_pins_vram)
static size_t ggml_backend_cuda_pins_pending_fork(void) {
    std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
    size_t n = 0;
    for (const auto & kv : g_cuda_reg) {
        const size_t d = kv.second->done.load();
        n += kv.second->size > d ? kv.second->size - d : 0;
    }
    return n;
}

// Memory numbers logged with every big pin (no root needed): free, available, free pages inside CMA page blocks, free 2 MiB blocks. A long-term pin
// (cudaHostRegister) cannot leave a page in a CMA page block: the kernel migrates each such page first, which needs free memory outside CMA. This box
// has 4485 CMA page blocks (8.8 GiB) with CmaTotal 0, so a buffer populated under pressure lands partly in them; "cma landed" below is how much.
struct ggml_cuda_pin_mem { size_t free_b = 0, avail_b = 0, cma_b = 0; };
static ggml_cuda_pin_mem ggml_cuda_pin_mem_now() {
    ggml_cuda_pin_mem m;
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256]; unsigned long long kb = 0;
        while (fgets(line, sizeof line, f)) {
            if      (sscanf(line, "MemFree: %llu kB", &kb) == 1)      { m.free_b  = (size_t) kb << 10; }
            else if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { m.avail_b = (size_t) kb << 10; }
            else if (sscanf(line, "CmaFree: %llu kB", &kb) == 1)      { m.cma_b   = (size_t) kb << 10; }
        }
        fclose(f);
    }
    return m;
}

// Pinned blocks of the RAM pool that nobody uses now: they stay pinned and the next buffer is lent one. A text model that waits in RAM while pictures are made took and
// pinned the same 14.4 GiB for each picture, over 3 s of it
static thread_local bool t_cuda_pins_stay = false;
static std::map<void *, std::unique_ptr<ggml_cuda_reg_state>> g_cuda_idle;   // under g_cuda_reg_mtx
static void ggml_cuda_reg_undo(ggml_cuda_reg_state & st) {
    for (size_t off = 0; off < st.done; off += st.chunk) { CUDA_CHECK(cudaHostUnregister(st.base + off)); }
}
static void * ggml_cuda_idle_take(size_t size) {
    std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
    auto best = g_cuda_idle.end();
    for (auto it = g_cuda_idle.begin(); it != g_cuda_idle.end(); ++it) {
        const size_t n = it->second->size;
        if (n >= size && n / 2 < size && (best == g_cuda_idle.end() || n < best->second->size)) { best = it; }   // the smallest that holds it, at least half used
    }
    if (best == g_cuda_idle.end()) { return nullptr; }
    void * p = best->first;
    GGML_LOG_WARN("ram pool: %.1f MiB lent from a block of %.1f MiB that is pinned already\n", size / 1048576.0, best->second->size / 1048576.0);
    g_cuda_reg[p] = std::move(best->second);
    g_cuda_idle.erase(best);
    return p;
}
static void ggml_cuda_idle_drop() {
    std::map<void *, std::unique_ptr<ggml_cuda_reg_state>> idle;
    {
        std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
        idle.swap(g_cuda_idle);
    }
    for (auto & [p, st] : idle) { ggml_cuda_reg_undo(*st); ggml_cuda_area_unmap(p); }
}
// 1: what this thread frees stays pinned for the next buffer, 0: no more, -1: the idle blocks go back to the system
static void ggml_backend_cuda_pins_stay_fork(int on) {
    if (on < 0) { ggml_cuda_idle_drop(); } else { t_cuda_pins_stay = on > 0; }
}

static void ggml_backend_cuda_host_buffer_free_registered(ggml_backend_buffer_t buffer) {
    std::unique_ptr<ggml_cuda_reg_state> st;
    {
        std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
        auto it = g_cuda_reg.find(buffer->context);
        if (it != g_cuda_reg.end()) {
            st = std::move(it->second);
            g_cuda_reg.erase(it);
        }
        g_cuda_deferred.erase(std::remove_if(g_cuda_deferred.begin(), g_cuda_deferred.end(), [&](const ggml_cuda_deferred_buf & b) { return b.p == (char *) buffer->context; }), g_cuda_deferred.end());
    }
    if (st) {
        if (st->th.joinable()) { st->th.join(); }
        // shortcut: free RAM is looked at here only, let the RAM pool take idle blocks back when another part of the program runs short later
        if (t_cuda_pins_stay && st->fd < 0 && st->done >= st->size && ggml_cuda_pin_mem_now().avail_b > st->size) {
            std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
            g_cuda_idle[buffer->context] = std::move(st);
            return;
        }
        ggml_cuda_reg_undo(*st);
        if (st->fd >= 0) {
            munmap(buffer->context, st->map_len);
            close(st->fd);
            if (!st->warm && !st->committed) { unlink(st->part.c_str()); } // a fill that never finished leaves nothing behind
            return;
        }
    }
    ggml_cuda_area_unmap(buffer->context);
}


// Registers the range: by default in one call here; with GGML_CUDA_REG_CHUNK_MB the first chunk here and the rest on a thread while the loader
// reads (do not use: see below). Keeps the state for the free function and the cache hooks. release() gives the range back (munmap etc.) when the
// register is refused.
static bool ggml_cuda_register_chunked(char * ptr, size_t size, std::unique_ptr<ggml_cuda_reg_state> & st, int64_t t_pop, std::function<void()> release, size_t cma_landed = 0, bool prelock = true) {
    const unsigned reg_flags = cudaHostRegisterPortable | cudaHostRegisterMapped;
    st->base  = ptr;
    st->size  = size;
    // One registration by default. In chunks (GGML_CUDA_REG_CHUNK_MB) a tensor that straddles two registered ranges makes cudaMemcpyAsync fail with
    // "invalid argument" at the first prompt batch (measured: 4 GiB chunks crash GLM 3.0 perplexity, one registration gives PPL 6.6026).
    st->chunk = std::max<size_t>(2u << 20, getenv("GGML_CUDA_REG_CHUNK_MB") ? (size_t) atoll(getenv("GGML_CUDA_REG_CHUNK_MB")) << 20 : size);
    const size_t first = std::min(st->chunk, size);
    // The registration pins every page and can stall for minutes when the kernel must migrate the pages out of CMA page blocks or swap them back in under
    // reclaim throttling (2026-11-07: GLM 3.5-bit's 5.1 GiB pass buffer, pinned at the end of the load beside 101.5 GiB of pinned weights, stalled 180 s on
    // two builds in a row; healthy pins of the same size took 0.2-15.7 s). ggml_cuda_host_malloc_registered avoids the cause (see fault_in_register). A pin
    // that still stalls cannot be worked around in the process: the stuck call holds the process's memory map, so falling back to pageable memory after
    // the timeout hung the server in state D for 10 minutes (pinfix1, 2026-11-07). After as long as a slow healthy pin takes (10 s + 100 MB/s,
    // GGML_CUDA_PIN_STALL_S overrides) the process bails with exit code 75 (EX_TEMPFAIL) instead, so the harness starts it again (the exit kills the call).
    const double  limit_s = getenv("GGML_CUDA_PIN_STALL_S") ? atof(getenv("GGML_CUDA_PIN_STALL_S")) : 10.0 + first / 100e6;
    // Locked from the populate to the end of the register: a populated page that is not pinned yet can be swapped out under memory pressure (zram takes the
    // zero pages for free), and the register then faults every such page back in under reclaim throttling, for minutes (2026-11-03: GLM's staging block
    // 4.8 GiB out at the start of a pass, then 946 pages/s back in; MiMo's last weight chunk at load hit the 180 s PIN_STALL three times). mlock only locks
    // pages already present (and faults in any that left meanwhile); refused (RLIMIT_MEMLOCK) it changes nothing. Unlocked after the register: the
    // driver's pin holds the pages from then on, and --moe pin-mlock decides alone whether the weights stay locked.
    const bool locked = prelock && mlock(ptr, first) == 0;   // not when the register is to fault the pages in itself (mlock would populate them)
    struct reg_call { std::atomic<int> state{0}; cudaError_t err = cudaSuccess; };
    auto rc = std::make_shared<reg_call>();
    const ggml_cuda_pin_mem m0 = ggml_cuda_pin_mem_now();
    std::thread([rc, ptr, first, reg_flags] { rc->err = cudaHostRegister(ptr, first, reg_flags); rc->state = 1; }).detach();
    const int64_t t_reg = ggml_time_us();
    bool stalled = false;
    while (rc->state == 0 && !stalled) {
        stalled = ggml_time_us() - t_reg > (int64_t) (limit_s * 1e6);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    const double took = (ggml_time_us() - t_reg) / 1e6;
    const ggml_cuda_pin_mem m1 = ggml_cuda_pin_mem_now();
    char mem[400];
    snprintf(mem, sizeof mem, "free %.1f/%.1f GiB, available %.1f/%.1f GiB, CMA free %.2f/%.2f GiB (before/after), %.2f GiB of the buffer landed in CMA blocks, free 2 MiB blocks %.1f GiB, %s",
             m0.free_b / 1073741824.0, m1.free_b / 1073741824.0, m0.avail_b / 1073741824.0, m1.avail_b / 1073741824.0, m0.cma_b / 1073741824.0, m1.cma_b / 1073741824.0,
             cma_landed / 1073741824.0, ggml_cuda_free_huge_bytes() / 1073741824.0, prelock ? "populated first" : "faulted in by the register");
    if (stalled) {
        fprintf(stderr, "ggml_cuda_host_malloc_registered: [PIN_STALL] cudaHostRegister of %.1f GiB made no progress in %.0f s; %s. Bailing with exit code 75 so the harness starts "
                        "the server again (a stuck pin holds the process's memory map: no fallback can run beside it).\n", first / 1073741824.0, took, mem);
        fflush(stderr);
        _exit(75);
    }
    if (rc->err != cudaSuccess) {
        // a refused pin returns at once and holds nothing: this buffer and every later pin of 1 GiB or more use pageable memory (correct, copies slower)
        (void) cudaGetLastError();
        fprintf(stderr, "ggml_cuda_host_malloc_registered: [PIN_FAIL_PAGEABLE] cudaHostRegister of %.1f GiB failed after %.1f s: %s; %s. Pageable memory from here on.\n",
                first / 1073741824.0, took, cudaGetErrorString(rc->err), mem);
        g_cuda_pin_gave_up = true;
        if (locked) { munlock(ptr, first); }
        release();
        return false;
    }
    if (first >= (1ull << 30)) {
        GGML_LOG_WARN("ggml_cuda_host_malloc_registered: pinned %.1f GiB in %.2f s (%.0f MB/s, limit %.0f s); %s\n", first / 1073741824.0, took, first / 1e6 / std::max(took, 1e-3), limit_s, mem);
    }
    if (locked) { munlock(ptr, first); }
    st->done = first;
    ggml_cuda_reg_state * sp = st.get();
    if (first < size) {
        sp->th = std::thread([sp, reg_flags, t_pop] {
            for (size_t off = sp->chunk; off < sp->size; off += sp->chunk) {
                if (cudaHostRegister(sp->base + off, std::min(sp->chunk, sp->size - off), reg_flags) != cudaSuccess) {
                    (void) cudaGetLastError();
                    fprintf(stderr, "ggml_cuda_host_malloc_registered: registering chunk at %zu GiB failed, the rest stays unpinned\n", off >> 30);
                    return;
                }
                munlock(sp->base + off, std::min(sp->chunk, sp->size - off));   // populated locked, see ggml_cuda_populate
                sp->done = std::min(sp->size, off + sp->chunk);
            }
            GGML_LOG_WARN("ggml_cuda_host_malloc_registered: all registered %.1f s after populate\n", (ggml_time_us() - t_pop) / 1e6);
        });
    } else {
        GGML_LOG_WARN("ggml_cuda_host_malloc_registered: registered in %.1f s\n", (ggml_time_us() - t_pop) / 1e6);
    }
    std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
    g_cuda_reg[ptr] = std::move(st);
    return true;
}

// Weights cache: the loader names the buffer by the model's fingerprint (op 0 of ggml_backend_cuda_host_cache); with GGML_CUDA_HUGEFS=<hugetlbfs mount,
// pagesize=1G> the buffer is a file there. Complete file (<key>.w): mapped as is, the loader skips reading. Otherwise <key>.part is created, filled by the
// loader and renamed on commit. Any failure (no mount, pool too small, a second process filling) returns null and the normal path runs.
static thread_local std::string g_host_cache_key;

// Free pages of the 1 GiB pool that nobody has reserved, in bytes.
static size_t ggml_cuda_hugefs_avail_bytes() {
    size_t v[2] = { 0, 0 };
    const char * names[2] = { "free_hugepages", "resv_hugepages" };
    for (int i = 0; i < 2; i++) {
        char path[128]; snprintf(path, sizeof(path), "/sys/kernel/mm/hugepages/hugepages-1048576kB/%s", names[i]);
        if (FILE * f = fopen(path, "r")) { unsigned long long n = 0; if (fscanf(f, "%llu", &n) == 1) { v[i] = (size_t) n; } fclose(f); }
    }
    return v[0] > v[1] ? (v[0] - v[1]) << 30 : 0;
}

// Not enough free pages for a new cache file: delete the least recently used complete ones that nobody has mapped (a running process holds a shared
// lock on its file, so a model in use is never evicted). Stale unfinished fills (no lock holder) go first.
static void ggml_cuda_hugefs_evict(const std::string & dir, size_t need) {
    if (ggml_cuda_hugefs_avail_bytes() >= need) {
        return;
    }
    struct cand { std::string path; time_t t; bool part; };
    std::vector<cand> c;
    if (DIR * d = opendir(dir.c_str())) {
        while (struct dirent * e = readdir(d)) {
            const std::string n = e->d_name;
            const bool part = n.size() > 7 && n.compare(n.size() - 7, 7, ".w.part") == 0;
            if (!part && !(n.size() > 2 && n.compare(n.size() - 2, 2, ".w") == 0)) { continue; }
            struct stat sb;
            const std::string path = dir + "/" + n;
            if (stat(path.c_str(), &sb) == 0) { c.push_back({ path, part ? 0 : sb.st_mtime, part }); }
        }
        closedir(d);
    }
    std::sort(c.begin(), c.end(), [](const cand & a, const cand & b) { return a.t < b.t; });
    for (const auto & x : c) {
        const int fd = open(x.path.c_str(), O_RDWR);
        if (fd < 0) { continue; }
        if (flock(fd, LOCK_EX | LOCK_NB) == 0) {                      // nobody maps it
            GGML_LOG_WARN("ggml_cuda_host_malloc_registered: pool full, evicting %s\n", x.path.c_str());
            unlink(x.path.c_str());
        }
        close(fd);                                                     // the pages return to the pool once the file is closed and unlinked
        if (ggml_cuda_hugefs_avail_bytes() >= need) { return; }
    }
}

// Before a load maps its cache file: remove the unfinished fills (.w.part) a killed load left behind. A running process holds a lock on its
// file, so only the dead ones go. Complete files stay (a wrong-size file of this key is replaced below, the rest is evicted by use).
static void ggml_cuda_hugefs_purge(const std::string & dir) {
    DIR * d = opendir(dir.c_str());
    if (!d) {
        return;
    }
    while (struct dirent * e = readdir(d)) {
        const std::string n = e->d_name;
        if (!(n.size() > 7 && n.compare(n.size() - 7, 7, ".w.part") == 0)) { continue; }
        const std::string path = dir + "/" + n;
        const int fd = open(path.c_str(), O_RDWR);
        if (fd < 0) { continue; }
        if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
            GGML_LOG_WARN("ggml_cuda_host_malloc_registered: removing unfinished fill %s\n", path.c_str());
            unlink(path.c_str());
        }
        close(fd);
    }
    closedir(d);
}

static char * ggml_cuda_hugefs_map(size_t size, const std::string & key, std::unique_ptr<ggml_cuda_reg_state> & st) {
    const char * dir = getenv("GGML_CUDA_HUGEFS");
    if (!dir || !*dir || key.empty()) {
        return nullptr;
    }
    const size_t gib = (size_t) 1 << 30, len = (size + gib - 1) & ~(gib - 1);
    st->fin  = std::string(dir) + "/" + key + ".w";
    st->part = st->fin + ".part";
    ggml_cuda_hugefs_purge(dir);
    int fd = open(st->fin.c_str(), O_RDWR);
    bool warm = false;
    struct stat sb;
    if (fd >= 0) {
        if (fstat(fd, &sb) == 0 && (size_t) sb.st_size == len && flock(fd, LOCK_SH | LOCK_NB) == 0) {   // held while mapped: keeps it from being evicted
            warm = true;
            futimens(fd, nullptr);                                                                      // most recently used
        } else {
            close(fd); fd = -1;
        }
    }
    if (!warm) {
        ggml_cuda_hugefs_evict(dir, len);
        fd = open(st->part.c_str(), O_RDWR | O_CREAT, 0664);
        if (fd < 0) { return nullptr; }
        if (flock(fd, LOCK_EX | LOCK_NB) != 0) { close(fd); return nullptr; }            // another process is filling it
        if (ftruncate(fd, 0) != 0 || ftruncate(fd, (off_t) len) != 0) { close(fd); unlink(st->part.c_str()); return nullptr; }
    }
    void * p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);       // reserves the pages now: ENOMEM if the pool is too small
    if (p == MAP_FAILED) {
        close(fd);
        if (!warm) { unlink(st->part.c_str()); }
        // The pool cannot back the file although no process holds a cache file (a locked file means a second server is using the pool: then this
        // load falls back as before). The pool is broken (pages leaked by a killed process, fragmented, mount stale): bail so the harness can
        // unmount and mount it again (run.py hugepool) and start this server once more.
        bool held = false;
        if (DIR * d = opendir(dir)) {
            while (struct dirent * e = readdir(d)) {
                const std::string n = e->d_name;
                if (n == "." || n == "..") { continue; }
                const int f2 = open((std::string(dir) + "/" + n).c_str(), O_RDWR);
                if (f2 >= 0) { held = held || flock(f2, LOCK_EX | LOCK_NB) != 0; close(f2); }
            }
            closedir(d);
        }
        if (!held) {
            fprintf(stderr, "ggml_cuda_host_malloc_registered: [PIN_FAIL] %.1f GiB cache file cannot be mapped from the huge page pool (%.0f GiB free of the pool), "
                            "no other process holds it: bailing with exit code 75 so the harness can unmount and mount the pool again\n",
                    len / 1073741824.0, ggml_cuda_hugefs_avail_bytes() / 1073741824.0);
            fflush(stderr);
            _exit(75);
        }
        return nullptr;
    }
    st->fd = fd; st->warm = warm; st->map_len = len;
    if (!warm) { ggml_cuda_populate((char *) p, len, false); }
    return (char *) p;
}

static void * ggml_cuda_host_malloc_registered(size_t size) {
    if (size < (1ull << 30) || getenv("GGML_CUDA_NO_PINNED") != nullptr || getenv("GGML_CUDA_NO_REGISTERED") != nullptr || g_cuda_pin_gave_up) {   // NO_REGISTERED: plain cudaMallocHost (experiment)
        return nullptr;
    }
    if (void * p = ggml_cuda_idle_take(size)) { return p; }
    ggml_cuda_idle_drop();   // none fits: their RAM is for this one
    const int64_t t_start = ggml_time_us();
    const size_t  cma0    = ggml_cuda_pin_mem_now().cma_b;
    {
        auto st = std::make_unique<ggml_cuda_reg_state>();
        if (char * hp = ggml_cuda_hugefs_map(size, g_host_cache_key, st)) {
            const int64_t t_pop = ggml_time_us();
            const bool warm = st->warm; const size_t len = st->map_len; const int fd = st->fd; const std::string part = st->part;
            GGML_LOG_WARN("%s: %.1f GiB hugetlbfs cache %s mapped in %.1f s\n", __func__, size / 1073741824.0, warm ? "(warm)" : "(cold, filling)", (t_pop - t_start) / 1e6);
            if (ggml_cuda_register_chunked(hp, size, st, t_pop, [hp, len, fd, warm, part] { munmap(hp, len); close(fd); if (!warm) { unlink(part.c_str()); } })) {
                return hp;
            }
        }
    }
    if (g_cuda_pin_gave_up) { return nullptr; }   // a pin was refused: pageable memory (see ggml_cuda_register_chunked)
    // the base is 1 GiB aligned so the whole buffer can sit on 1 GiB pages
    // The address range is rounded up to whole 1 GiB pages, so the pool can cover the tail of the buffer too (below). Before 2026-10-17 the pool part was
    // rounded DOWN: a 2.5 GiB attention-mask buffer got 2 pool pages and 0.5 GiB of transparent huge pages, and pinning that half GiB stalled for 180 s
    // (PIN_STALL) with 5 pool pages free. The free path unmaps the whole range (st->map_len).
    const size_t gib = (size_t) 1 << 30;
    const size_t size_r = (size + gib - 1) & ~(gib - 1);
    char * ptr = (char *) ggml_cuda_area_map(size_r, gib, size);
    if (!ptr) {
        return nullptr;
    }
    const size_t two_mb = 2u << 20;
    // the loader's weights (ggml_backend_cuda_pin_defer): handed out unpopulated and unpinned, pinned in place after the reads. Reserved huge pages populate
    // without faults (15 GiB/s), so a buffer they can cover keeps the path below.
    if (g_cuda_pin_defer.load() && ggml_cuda_free_reserved_huge_bytes((size_t) 1 << 30) == 0 && ggml_cuda_free_reserved_huge_bytes(two_mb) == 0) {
        bool locked = false;
#ifdef MLOCK_ONFAULT
        locked = mlock2(ptr, size, MLOCK_ONFAULT) == 0;   // each page locked as a read faults it in: nothing can be swapped out before the pin (see ggml_cuda_populate)
#endif
        auto st = std::make_unique<ggml_cuda_reg_state>();
        st->base = ptr; st->size = size; st->chunk = size; st->map_len = size_r;   // done = 0: nothing registered, the free path only unmaps
        std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
        g_cuda_reg[ptr] = std::move(st);
        g_cuda_deferred.push_back({ ptr, size, locked, g_cuda_pin_defer.load() == 1 });
        GGML_LOG_WARN("%s: %.1f GiB handed out unpinned%s, pinned in place after the loader's reads\n", __func__, size / 1073741824.0, locked ? " (pages locked as they fault in)" : "");
        return ptr;
    }
    // 1. reserved huge pages (1 GiB first, then 2 MiB): taken whole from the pool, no compaction, no stall; the part before the first aligned
    //    address and whatever the pool cannot cover go to the paths below
    size_t head = 0, reserved = 0, rpage = 0;
    for (const size_t page : { (size_t) 1 << 30, two_mb }) {
        const size_t h = (page - ((uintptr_t) ptr & (page - 1))) & (page - 1);
        if (size <= h + page) { continue; }
        // whole pages from the pool; the last one partly used when the pool has it free with one page to spare (the weights, 107.7 GiB of a 108-page
        // pool, keep their THP tail and leave the last page to the graph buffers) and the buffer is over half a page (small buffers must not eat the
        // pool); the tail would otherwise go to THP, whose pinning can stall under memory pressure
        const size_t need_up = (size - h + page - 1) & ~(page - 1);
        const size_t avail_p = ggml_cuda_free_reserved_huge_bytes(page);
        const size_t want = (size - h > page / 2 && need_up + page <= avail_p && h + need_up <= size_r) ? need_up : (std::min(size - h, avail_p) & ~(page - 1));
        const int    hsh  = (page == ((size_t) 1 << 30) ? 30 : 21) << 26; // MAP_HUGE_SHIFT
        if (want > 0 && mmap(ptr + h, want, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_HUGETLB | hsh, -1, 0) != MAP_FAILED) {
            head = h; reserved = want; rpage = page;
            ggml_cuda_populate(ptr + head, reserved, false);
            break;
        }
    }
    // 2. transparent huge pages for what the free 2 MiB blocks cover (70%: other processes allocate meanwhile, and the kernel keeps free blocks for its own use), 3. the rest 4 KiB pages
    char * rest = ptr + (reserved ? head + reserved : 0);
    const size_t rest_n = reserved && head + reserved >= size ? 0 : size - (reserved ? head + reserved : 0);   // 0: the pool covers the whole buffer
    if (reserved && head > 0) {
        madvise(ptr, head, MADV_NOHUGEPAGE);
        ggml_cuda_populate(ptr, head, true);
    }
    const size_t huge = rest_n == 0 ? 0 : std::min(rest_n, (size_t) ((double) ggml_cuda_free_huge_bytes() * (getenv("GGML_CUDA_THP_SHARE") ? atof(getenv("GGML_CUDA_THP_SHARE")) : 0.7)) & ~(size_t) (two_mb - 1));
    if (huge > 0) {
        madvise(rest, huge, MADV_HUGEPAGE);
        ggml_cuda_populate(rest, huge, true);
    }
    if (huge < rest_n) {
        madvise(rest + huge, rest_n - huge, MADV_NOHUGEPAGE);
        ggml_cuda_populate(rest + huge, rest_n - huge, true);
    }
    const int64_t t_pop = ggml_time_us();
    GGML_LOG_WARN("%s: %.1f GiB populated in %.1f s (%.1f reserved %zu MiB pages, %.1f THP, %.1f small)\n", __func__, size / 1073741824.0,
        (t_pop - t_start) / 1e6, reserved / 1073741824.0, rpage >> 20, huge / 1073741824.0, (rest_n - huge) / 1073741824.0);
    auto st = std::make_unique<ggml_cuda_reg_state>();
    st->map_len = size_r;
    const size_t cma1 = ggml_cuda_pin_mem_now().cma_b, cma_landed = cma0 > cma1 ? cma0 - cma1 : 0;   // free CMA pages the populate took
    // cudaHostRegister pins long term (FOLL_LONGTERM), and a long-term pin cannot leave a page in a CMA page block: every populated page there is migrated
    // first, which needs free memory outside CMA and crawls under pressure. This box has 8.8 GiB of CMA page blocks (CmaTotal 0), and late in a load the kernel
    // serves the buffer from them: GLM 3.5-bit's 5.1 GiB pass buffer pinned at 3818 then 1011 MB/s as 0.9 then 3.3 GiB of it landed there, then stalled
    // with 3.8 GiB there (pinfix2, 2026-11-07). Pages the register faults in itself are allocated outside CMA (the kernel's pin allocation context), so
    // nothing has to move. So when more than an eighth of the buffer landed in CMA, its pages are given back here and the register faults them in.
    // Measured after the populate, not predicted: the kernel's choice of CMA did not follow free memory (a rule on CMA free > half of free never fired).
    const bool fault_in_register = cma_landed > size / 8 && rest_n > 0 && getenv("GGML_CUDA_PIN_POPULATE") == nullptr;
    if (fault_in_register) {
        if (reserved && head > 0) { munlock(ptr, head); madvise(ptr, head, MADV_DONTNEED); }   // the 4 KiB head; reserved huge pages are never in CMA
        munlock(rest, rest_n);
        madvise(rest, rest_n, MADV_DONTNEED);
        GGML_LOG_WARN("%s: %.1f GiB: %.2f GiB of it landed in CMA page blocks (more than 1/8), pages given back, the register faults them in outside CMA\n",
                __func__, size / 1073741824.0, cma_landed / 1073741824.0);
    }
    if (!ggml_cuda_register_chunked(ptr, size, st, t_pop, [ptr] { ggml_cuda_area_unmap(ptr); }, cma_landed, !fault_in_register)) {
        return nullptr;
    }
    return ptr;
}

// One deferred buffer pinned in place through ggml_cuda_register_chunked (its stall guard and refusal rules). A refused one stays pageable with its data
// (copies slower, still right). Locked on fault: no lock pass before the register and none taken off after it, the pages stay on the unevictable list (what
// --moe pin-mlock wants, which then finds the range locked already and returns at once: 3.8 s for GLM 3.0's 100.5 GiB otherwise). Not locked (RLIMIT_MEMLOCK):
// the old prelock.
static std::atomic<size_t> g_cuda_deferred_early_n{0}, g_cuda_deferred_early_b{0}, g_cuda_deferred_refused{0};
static bool ggml_cuda_pin_deferred_buf(const ggml_cuda_deferred_buf & b) {
    auto st = std::make_unique<ggml_cuda_reg_state>();
    {
        std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
        auto it = g_cuda_reg.find(b.p);
        if (it == g_cuda_reg.end()) { return false; }   // freed meanwhile
        st->map_len = it->second->map_len;
    }
    if (ggml_cuda_register_chunked(b.p, b.n, st, ggml_time_us(), [] {}, 0, !b.onfault)) { return true; }
    g_cuda_deferred_refused++;
    return false;
}

// the loader, on one read thread: the last read into this buffer has landed, it is pinned now while the other buffers still read
static void ggml_backend_cuda_pin_deferred_one(void * p) {
    ggml_cuda_deferred_buf b{};
    {
        std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
        auto it = std::find_if(g_cuda_deferred.begin(), g_cuda_deferred.end(), [p](const ggml_cuda_deferred_buf & x) { return x.p == p; });
        if (it == g_cuda_deferred.end()) { return; }
        b = *it;
        g_cuda_deferred.erase(it);
    }
    if (ggml_cuda_pin_deferred_buf(b)) { g_cuda_deferred_early_n++; g_cuda_deferred_early_b += b.n; }
}

// on: big host buffers are handed out unpinned (ggml_cuda_host_malloc_registered); off: every such buffer not pinned yet (by ggml_backend_cuda_pin_deferred_one
// during the reads) is pinned in place now, one registration each, on 4 threads
// 2: the loader's weight buffers are allocated (the async read starts), later ones are deferred as holding no weights; 3: a context is built and waits for
// the reads: the deferred buffers that hold no weights (its graph buffers, final now) are pinned on this thread while the reads still run. They have no read
// to wait for: qni4's 26.8 GiB pass buffer was pinned after the reads, 5.2 s of a 20.9 s start.
static void ggml_backend_cuda_pin_defer(int on) {
    if (on == 1) { g_cuda_pin_defer = 1; g_cuda_deferred_early_n = 0; g_cuda_deferred_early_b = 0; g_cuda_deferred_refused = 0; return; }
    if (on == 2) { if (g_cuda_pin_defer.load() == 1) { g_cuda_pin_defer = 2; } return; }
    if (on == 3) {
        std::vector<ggml_cuda_deferred_buf> mine;
        {
            std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
            for (auto it = g_cuda_deferred.begin(); it != g_cuda_deferred.end(); ) {
                if (it->weights) { ++it; } else { mine.push_back(*it); it = g_cuda_deferred.erase(it); }
            }
        }
        if (mine.empty()) { return; }
        const int64_t t0 = ggml_time_us();
        size_t pinned = 0;
        for (const auto & b : mine) { if (ggml_cuda_pin_deferred_buf(b)) { pinned += b.n; } }
        GGML_LOG_WARN("ggml_cuda_host_malloc_registered: %zu buffers without weights (%.1f GiB) pinned in place while the weights read, in %.2f s\n", mine.size(), pinned / 1073741824.0, (ggml_time_us() - t0) / 1e6);
        return;
    }
    g_cuda_pin_defer = 0;
    std::vector<ggml_cuda_deferred_buf> todo;
    {
        std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
        todo.swap(g_cuda_deferred);
    }
    const int64_t t0 = ggml_time_us();
    std::atomic<size_t> next{0}, pinned{0};
    auto work = [&] {
        for (size_t i; (i = next++) < todo.size(); ) {
            if (ggml_cuda_pin_deferred_buf(todo[i])) { pinned += todo[i].n; }
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < 4 && (size_t) t < todo.size(); ++t) { th.emplace_back(work); }
    work();
    for (auto & t : th) { t.join(); }
    if (g_cuda_deferred_early_n.load() == 0 && todo.empty()) { return; }
    char refused[64] = "";
    if (g_cuda_deferred_refused.load()) { snprintf(refused, sizeof refused, ", %zu refused: pageable", g_cuda_deferred_refused.load()); }
    GGML_LOG_WARN("ggml_cuda_host_malloc_registered: pinned in place: %zu buffers (%.1f GiB) as their reads ended, %zu (%.1f GiB) after the loader's reads in %.2f s%s\n",
            g_cuda_deferred_early_n.load(), g_cuda_deferred_early_b.load() / 1073741824.0, todo.size(), pinned.load() / 1073741824.0, (ggml_time_us() - t0) / 1e6, refused);
}
#endif

// ops: 0 = set the cache key of the next host buffer allocation on this thread (null: none); 1 = state of a buffer (0 none, 1 cold, being filled, 2 warm);
//      2 = commit a filled buffer (renames <key>.w.part to <key>.w)
static int ggml_backend_cuda_host_cache(int op, void * arg) {
#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (op == 0) {
        g_host_cache_key = arg ? (const char *) arg : "";
        return 0;
    }
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t) arg;
    std::lock_guard<std::mutex> lk(g_cuda_reg_mtx);
    auto it = g_cuda_reg.find(buffer->context);
    if (it == g_cuda_reg.end() || it->second->fd < 0) {
        return 0;
    }
    auto & st = *it->second;
    if (op == 1) {
        return st.warm ? 2 : 1;
    }
    if (!st.warm && !st.committed && rename(st.part.c_str(), st.fin.c_str()) == 0) {
        st.committed = true;
        return 1;
    }
#else
    GGML_UNUSED(op); GGML_UNUSED(arg);
#endif
    return 0;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (void * reg = ggml_cuda_host_malloc_registered(size)) {
        ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(reg, size);
        buffer->buft = buft;
        buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_registered;
        return buffer;
    }
#endif
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

// GPU-side expert use counters for the stock-placement observer: one histogram per (device, layer),
// read back once at the end of the run (ggml_backend_cuda_obs_read).
std::atomic<bool> g_obs_on{false};
static std::mutex g_obs_mtx;
static std::map<std::pair<int,int>, std::pair<uint32_t *, int>> g_obs_counts;   // (device, layer) -> (device counts, n_expert)

static __global__ void k_obs_count(const char * ids, int64_t ne0, int64_t nb0, int64_t nb1, int64_t n, uint32_t * counts, int n_expert) {
    const int64_t k = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= n) {
        return;
    }
    const int32_t id = *(const int32_t *) (ids + (k/ne0)*nb1 + (k%ne0)*nb0);
    if (id >= 0 && id < n_expert) {
        atomicAdd(&counts[id], 1u);
    }
}

// fork: the same counters for PROMPT batches, for the expert cache's heat (which experts a prompt used: the ones the answer is likely to need next). The
// host used to count them per expert and tensor through a callback (GGML_PF_COUNT, off for its host cost); here one histogram kernel per expert matmul adds
// the batch's expert ids on the card, and the cache reads all layers once per prompt (ggml_backend_cuda_obs_prompt_read_fork). The arrays are allocated
// once at load (ggml_backend_cuda_obs_prompt_init_fork), never at run time. Gate tensor only: one count per layer.
std::atomic<bool> g_obs_prompt_on{false};
static std::mutex        g_obs_prompt_mtx;
static uint32_t *        g_obs_prompt[GGML_CUDA_MAX_DEVICES] = {};   // per device: n_layer x n_expert counters
static int               g_obs_prompt_layers = 0, g_obs_prompt_experts = 0;

static bool ggml_backend_cuda_obs_prompt_init_fork(int device, int n_layer, int n_expert) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || n_layer <= 0 || n_expert <= 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_obs_prompt_mtx);
    if (g_obs_prompt[device]) {
        return true;
    }
    ggml_cuda_set_device(device);
    void * p = nullptr;
    if (cudaMalloc(&p, (size_t) n_layer * n_expert * sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    CUDA_CHECK(cudaMemset(p, 0, (size_t) n_layer * n_expert * sizeof(uint32_t)));
    g_obs_prompt[device]  = (uint32_t *) p;
    g_obs_prompt_layers   = n_layer;
    g_obs_prompt_experts  = n_expert;
    g_obs_prompt_on       = true;
    return true;
}

// used[(layer)*n_expert + e] |= 1 for every expert some card counted since the last read; the counters are cleared. Call when the cards are idle (after a
// prompt's synchronize). Returns false when nothing was counted.
static bool ggml_backend_cuda_obs_prompt_read_fork(int n_layer, int n_expert, uint8_t * used) {
    std::lock_guard<std::mutex> lk(g_obs_prompt_mtx);
    if (n_layer != g_obs_prompt_layers || n_expert != g_obs_prompt_experts) {
        return false;
    }
    bool any = false;
    std::vector<uint32_t> h((size_t) n_layer * n_expert);
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        if (!g_obs_prompt[d]) {
            continue;
        }
        ggml_cuda_set_device(d);
        if (cudaMemcpy(h.data(), g_obs_prompt[d], h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        CUDA_CHECK(cudaMemset(g_obs_prompt[d], 0, h.size() * sizeof(uint32_t)));
        for (size_t i = 0; i < h.size(); ++i) {
            if (h[i]) { used[i] = 1; any = true; }
        }
    }
    return any;
}

// fork: --moe uniqdump (user 2026-10-29: "full set per req" from the router selections): one histogram per device, layer and expert counting EVERY router
// pick of every batch (prompt and answer alike); allocated once at load, only a kernel launch at run time (safe inside a CUDA graph capture). Read and
// cleared by ggml_backend_cuda_obs_full_read_fork when a request ends (the cards idle).
static std::atomic<bool> g_obs_full_on{false};
static std::mutex        g_obs_full_mtx;
static uint32_t *        g_obs_full[GGML_CUDA_MAX_DEVICES] = {};
static int               g_obs_full_layers = 0, g_obs_full_experts = 0;

static bool ggml_backend_cuda_obs_full_init_fork(int device, int n_layer, int n_expert) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || n_layer <= 0 || n_expert <= 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_obs_full_mtx);
    if (g_obs_full[device]) {
        return true;
    }
    ggml_cuda_set_device(device);
    void * p = nullptr;
    if (cudaMalloc(&p, (size_t) n_layer * n_expert * sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    CUDA_CHECK(cudaMemset(p, 0, (size_t) n_layer * n_expert * sizeof(uint32_t)));
    g_obs_full[device]  = (uint32_t *) p;
    g_obs_full_layers   = n_layer;
    g_obs_full_experts  = n_expert;
    g_obs_full_on       = true;
    return true;
}

// off for good once the expert cache's observer counts instead (its ids are the true experts; here the cache's MUL_MAT_ID sees slots)
static void ggml_backend_cuda_obs_full_off_fork(void) {
    g_obs_full_on = false;
}

// out[(layer)*n_expert + e] += the picks since the last read, over all cards; the counters are cleared. Returns false when nothing was counted.
static bool ggml_backend_cuda_obs_full_read_fork(int n_layer, int n_expert, uint64_t * out) {
    std::lock_guard<std::mutex> lk(g_obs_full_mtx);
    if (n_layer != g_obs_full_layers || n_expert != g_obs_full_experts) {
        return false;
    }
    bool any = false;
    std::vector<uint32_t> h((size_t) n_layer * n_expert);
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        if (!g_obs_full[d]) {
            continue;
        }
        ggml_cuda_set_device(d);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (cudaMemcpy(h.data(), g_obs_full[d], h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        CUDA_CHECK(cudaMemset(g_obs_full[d], 0, h.size() * sizeof(uint32_t)));
        for (size_t i = 0; i < h.size(); ++i) {
            out[i] += h[i];
            any |= h[i] != 0;
        }
    }
    return any;
}

// fork: --moe uniqtrace=N: the router picks of the first N answer tokens (batches of at most 8 tokens) of a request, per layer in token order, for the
// offline study of how the picks of one layer change from token to token (user 2026-10-29: "do 10 token gen layer 5 sees mostly sameish 10 activations
// having mostly sameish moe sets"). Per device: n_layer x N x kmax ids (int16) and n_layer write positions; one single-block kernel per layer and batch
// appends the batch's ids at the layer's position (device side, so a CUDA graph replays it right). Read and cleared with the counters.
static int16_t * g_obs_trace[GGML_CUDA_MAX_DEVICES]     = {};
static int32_t * g_obs_trace_pos[GGML_CUDA_MAX_DEVICES] = {};
static int       g_obs_trace_cap = 0;
static const int g_obs_trace_kmax = 16;

static __global__ void k_obs_trace(const char * ids, int64_t ne0, int64_t nb0, int64_t nb1, int64_t ntok, int16_t * out, int32_t * pos, int cap) {
    const int32_t p0 = *pos;
    for (int64_t k = threadIdx.x; k < ntok*ne0; k += blockDim.x) {
        const int64_t t = k/ne0, i = k%ne0;
        if (p0 + t < cap && i < 16) {
            out[(p0 + t)*16 + i] = (int16_t) *(const int32_t *) (ids + t*nb1 + i*nb0);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *pos = p0 + (int32_t) ntok;
    }
}

static bool ggml_backend_cuda_obs_trace_init_fork(int device, int n_layer, int cap) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || n_layer <= 0 || cap <= 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_obs_full_mtx);
    if (g_obs_trace[device]) {
        return true;
    }
    ggml_cuda_set_device(device);
    void * p = nullptr, * q = nullptr;
    if (cudaMalloc(&p, (size_t) n_layer * cap * g_obs_trace_kmax * sizeof(int16_t)) != cudaSuccess ||
        cudaMalloc(&q, (size_t) n_layer * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    CUDA_CHECK(cudaMemset(p, 0xff, (size_t) n_layer * cap * g_obs_trace_kmax * sizeof(int16_t)));
    CUDA_CHECK(cudaMemset(q, 0, (size_t) n_layer * sizeof(int32_t)));
    g_obs_trace[device]     = (int16_t *) p;
    g_obs_trace_pos[device] = (int32_t *) q;
    g_obs_trace_cap         = cap;
    return true;
}

// per layer: the number of traced tokens (n_tok[layer], at most cap) and their ids (out: n_layer x cap x 16, -1 = none); the first card that traced a
// layer gives it (a layer runs on one card in a layer split). The trace is cleared. Returns false when nothing was traced.
static bool ggml_backend_cuda_obs_trace_read_fork(int n_layer, int32_t * n_tok, int16_t * out) {
    std::lock_guard<std::mutex> lk(g_obs_full_mtx);
    if (n_layer != g_obs_full_layers || g_obs_trace_cap <= 0) {
        return false;
    }
    bool any = false;
    std::vector<int32_t> pos(n_layer);
    std::vector<int16_t> h((size_t) n_layer * g_obs_trace_cap * g_obs_trace_kmax);
    for (int l = 0; l < n_layer; ++l) { n_tok[l] = 0; }
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        if (!g_obs_trace[d]) {
            continue;
        }
        ggml_cuda_set_device(d);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(pos.data(), g_obs_trace_pos[d], pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h.data(), g_obs_trace[d], h.size() * sizeof(int16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemset(g_obs_trace_pos[d], 0, pos.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(g_obs_trace[d], 0xff, h.size() * sizeof(int16_t)));
        for (int l = 0; l < n_layer; ++l) {
            if (pos[l] <= 0 || n_tok[l] > 0) {
                continue;
            }
            n_tok[l] = std::min(pos[l], g_obs_trace_cap);
            const size_t o = (size_t) l * g_obs_trace_cap * g_obs_trace_kmax;
            std::copy(h.begin() + o, h.begin() + o + (size_t) n_tok[l] * g_obs_trace_kmax, out + o);
            any = true;
        }
    }
    return any;
}

// every MUL_MAT_ID node of the graph loop (fused into gate/up/glu or not: the fused path never calls ggml_cuda_mul_mat_id), gate tensor only: one count
// per router pick into the full counters, and the decode trace
static void ggml_cuda_obs_full_count(ggml_backend_cuda_context & ctx, const ggml_tensor * node, const ggml_tensor * ids) {
    const ggml_tensor * src0 = node->src[0];
    const char * nm = strstr(src0->name, "blk.");   // staged passes read the scheduler's copy, CUDA1#blk.12...#0
    if (nm == nullptr || !ggml_fork_obs_node(node) || ids->type != GGML_TYPE_I32 || ctx.device >= GGML_CUDA_MAX_DEVICES || !g_obs_full[ctx.device]) {
        return;
    }
    const int il = atoi(nm + 4);
    if (il < 0 || il >= g_obs_full_layers || (int) src0->ne[2] != g_obs_full_experts) {
        return;
    }
    const int64_t n = ids->ne[0]*ids->ne[1];
    k_obs_count<<<(unsigned) ((n + 127)/128), 128, 0, ctx.stream()>>>((const char *) ids->data, ids->ne[0], ids->nb[0], ids->nb[1], n,
            g_obs_full[ctx.device] + (size_t) il*g_obs_full_experts, g_obs_full_experts);
    if (g_obs_trace[ctx.device] && ids->ne[1] <= 8) {
        k_obs_trace<<<1, 256, 0, ctx.stream()>>>((const char *) ids->data, ids->ne[0], ids->nb[0], ids->nb[1], ids->ne[1],
                g_obs_trace[ctx.device] + (size_t) il*g_obs_trace_cap*g_obs_trace_kmax, g_obs_trace_pos[ctx.device] + il, g_obs_trace_cap);
    }
}

void ggml_cuda_obs_count(ggml_backend_cuda_context & ctx, const ggml_tensor * node, const ggml_tensor * ids) {
    const ggml_tensor * src0 = node->src[0];
    const char * nm = strstr(src0->name, "blk.");   // a staged pass reads the scheduler's copy, named CUDA1#blk.12.ffn_gate_exps.weight#0: anchored on "blk." no staged pass was ever counted
    if (nm == nullptr || !ggml_fork_obs_node(node) || ids->type != GGML_TYPE_I32) {
        return;
    }
    if (ids->ne[1] > 8) {   // > 8 tokens: a prompt batch, not the answer: the prompt counters (when the expert cache asked for them)
        const int il = atoi(nm + 4);
        uint32_t * base = g_obs_prompt_on.load(std::memory_order_relaxed) && ctx.device < GGML_CUDA_MAX_DEVICES ? g_obs_prompt[ctx.device] : nullptr;
        if (!base || il < 0 || il >= g_obs_prompt_layers || (int) src0->ne[2] != g_obs_prompt_experts) {
            return;
        }
        const int64_t n = ids->ne[0]*ids->ne[1];
        k_obs_count<<<(unsigned) ((n + 127)/128), 128, 0, ctx.stream()>>>((const char *) ids->data, ids->ne[0], ids->nb[0], ids->nb[1], n,
                base + (size_t) il*g_obs_prompt_experts, g_obs_prompt_experts);
        return;
    }
    if (!g_obs_on.load(std::memory_order_relaxed)) {
        return;
    }
    const int il = atoi(nm + 4);
    const int n_expert = (int) src0->ne[2];
    uint32_t * d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_obs_mtx);
        auto & e = g_obs_counts[{ctx.device, il}];
        if (!e.first) {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(ctx.stream(), &st);
            if (st != cudaStreamCaptureStatusNone || cudaMalloc(&e.first, n_expert*sizeof(uint32_t)) != cudaSuccess) {
                e.first = nullptr;
                return;
            }
            cudaMemset(e.first, 0, n_expert*sizeof(uint32_t));
            e.second = n_expert;
        }
        d = e.first;
    }
    const int64_t n = ids->ne[0]*ids->ne[1];
    k_obs_count<<<(unsigned) ((n + 127)/128), 128, 0, ctx.stream()>>>((const char *) ids->data, ids->ne[0], ids->nb[0], ids->nb[1], n, d, n_expert);
}

// counts[(layer)*n_expert + e] summed over devices; returns false when nothing was counted
static bool ggml_backend_cuda_obs_read(int n_layer, int n_expert, uint64_t * out) {
    bool any = false;
    std::lock_guard<std::mutex> lk(g_obs_mtx);
    std::vector<uint32_t> h;
    for (auto & kv : g_obs_counts) {
        if (!kv.second.first || kv.second.second != n_expert || kv.first.second >= n_layer) {
            continue;
        }
        h.resize(n_expert);
        ggml_cuda_set_device(kv.first.first);
        if (cudaMemcpy(h.data(), kv.second.first, n_expert*sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            continue;
        }
        for (int e = 0; e < n_expert; ++e) {
            out[(size_t) kv.first.second*n_expert + e] += h[e];
            any |= h[e] != 0;
        }
    }
    return any;
}

static void ggml_backend_cuda_obs_enable(bool on) {
    g_obs_on = on;
}

size_t ggml_cuda_top_k_scratch_fork(const ggml_tensor * dst, size_t top);     // top-k.cu
size_t ggml_cuda_argsort_scratch_fork(const ggml_tensor * dst, size_t top);   // argsort.cu
size_t ggml_cuda_soft_max_scratch_fork(const ggml_tensor * dst, size_t top);  // softmax.cu
size_t ggml_cuda_sum_scratch_fork(const ggml_tensor * dst, size_t top);       // sum.cu
size_t ggml_cuda_mean_scratch_fork(const ggml_tensor * dst, size_t top);      // mean.cu
size_t ggml_cuda_cumsum_scratch_fork(const ggml_tensor * dst, size_t top);    // cumsum.cu
size_t ggml_cuda_solve_tri_scratch_fork(const ggml_tensor * dst, size_t top); // solve_tri.cu
size_t ggml_cuda_ssm_scan_scratch_fork(const ggml_tensor * dst, size_t top);  // ssm-scan.cu
size_t ggml_cuda_conv2d_scratch_fork(const ggml_tensor * dst, size_t top);    // conv2d.cu
size_t ggml_cuda_conv3d_scratch_fork(const ggml_tensor * dst, size_t top);    // conv3d.cu
size_t ggml_cuda_top_k_rows_scratch_fork(const ggml_tensor * dst);            // top-k-mask.cu: upstream's grouped top-k rows (QSA selection, bug-log 53)
size_t ggml_cuda_mix_scratch_fork(const ggml_tensor * node);                  // mix-fork.cu: Inkling 2's fused depth mix (bug-log 53)
size_t ggml_cuda_ctrl_scratch_fork(const ggml_tensor * node);                 // ctrl-fork.cu: Inkling 2's fused loop controller (bug-log 53)
size_t ggml_cuda_hc_mix_scratch_fork(const ggml_tensor * node);               // hcmix-fork.cu: DeepSeek 4's fused hc mix (bug-log 53)
extern thread_local size_t * ggml_cuda_fattn_plan_fork;                        // fattn.cu, read by launch_fattn (fattn-common.cuh)
extern bool ggml_cuda_fattn_f16_scratch_fork[GGML_CUDA_MAX_DEVICES];           // fattn.cu

// ggml_cuda_flash_attn_ext: the kernel choice and launch_fattn run as in a real call, in plan mode (fattn-common.cuh): nothing is converted, taken or launched,
// launch_fattn adds what it would take. A call needs a backend context: one per device that never computes (no stream is made, the pool takes nothing).
static size_t ggml_cuda_fattn_scratch_fork(int device, const ggml_tensor * dst) {
    if (!ggml_cuda_flash_attn_ext_supported(device, dst)) {
        return 0;
    }
    static std::mutex mtx;
    static ggml_backend_cuda_context * plan_ctx[GGML_CUDA_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lock(mtx);
    if (!plan_ctx[device]) {
        plan_ctx[device] = new ggml_backend_cuda_context(device);
    }
    size_t top = 0;
    ggml_cuda_fattn_plan_fork = &top;
    ggml_cuda_flash_attn_ext(*plan_ctx[device], const_cast<ggml_tensor *>(dst));
    ggml_cuda_fattn_plan_fork = nullptr;
    return top;
}

// the most scratch any of the n nodes takes when they run on `device`; 0 for the ops that take none (and for any op without a mirror: GGML_CUDA_SCRATCH_CHECK=1
// lists those; the ops that take pool memory and have none are training ops: OUT_PROD, CROSS_ENTROPY_LOSS, and the tensor-parallel
// all-reduce). The pool asks this once per split of every new graph (the scheduler keeps the value until it splits again): one call per split, the device set
// once (some path tests read the current device's properties, ggml_cuda_should_use_mmq: shared memory per block; switching per node cost 0.2 ms per DeepSeek
// 4.1 decode step).
static int ggml_cuda_streams_fork();
static size_t ggml_cuda_stream_node_max_fork(const ggml_tensor * const * nodes, int n, const char ** name = nullptr);
static size_t ggml_backend_cuda_nodes_scratch_fork(int device, const ggml_tensor * const * nodes, int n) {
    ggml_cuda_fattn_f16_scratch_fork[device] = true;
    int prev = -1;
    size_t need = 0;
    size_t side = 0;   // the most a node takes that may run on a side stream of a planned graph (a product within the plan's 4 MiB)
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * node = nodes[i];
        switch (node->op) {
            case GGML_OP_MUL_MAT_ID: case GGML_OP_MUL_MAT: case GGML_OP_FLASH_ATTN_EXT: case GGML_OP_TOP_K: case GGML_OP_ARGSORT:
            case GGML_OP_SOFT_MAX: case GGML_OP_SUM: case GGML_OP_MEAN: case GGML_OP_CUMSUM: case GGML_OP_SOLVE_TRI: case GGML_OP_SSM_SCAN: case GGML_OP_CUSTOM:
            case GGML_OP_CONV_2D: case GGML_OP_CONV_3D: break;
            default: continue;
        }
        if (prev < 0) {
            CUDA_CHECK(cudaGetDevice(&prev));
            ggml_cuda_set_device(device);
        }
        switch (node->op) {
            case GGML_OP_MUL_MAT_ID:     need = std::max(need, ggml_cuda_mmid_scratch_fork(device, node));                            break;
            case GGML_OP_MUL_MAT: {
                // a fork fusion that replaces this matmul takes its own scratch, on the main stream or (its group movable) on a side stream (bug-log 53)
                const size_t mm = std::max({ ggml_cuda_mm_scratch_fork(device, node->src[0], node->src[1], node, 0), ggml_cuda_mix_scratch_fork(node),
                                             ggml_cuda_ctrl_scratch_fork(node), ggml_cuda_hc_mix_scratch_fork(node) });
                need = std::max(need, mm);
                {
                    static const bool dbg = getenv("GGML_CUDA_SCRATCH_DEBUG") != nullptr;
                    static int said = 0;
                    if (dbg && strncmp(node->name, "mtp_", 4) == 0 && said++ < 40) {
                        GGML_LOG_WARN("scratch est: %s %s x %s [%lld,%lld] -> %zu\n", node->name, ggml_type_name(node->src[0]->type), ggml_type_name(node->src[1]->type),
                                (long long) node->src[1]->ne[0], (long long) node->src[1]->ne[1], mm);
                    }
                }
                if (ggml_nbytes(node) <= GGML_STREAMS_NODE_MAX) { side = std::max(side, mm); }
                break;
            }
            case GGML_OP_FLASH_ATTN_EXT: need = std::max(need, ggml_cuda_fattn_scratch_fork(device, node));                           break;
            case GGML_OP_TOP_K:          need = std::max(need, ggml_cuda_top_k_scratch_fork(node, 0));                                break;
            case GGML_OP_ARGSORT:        need = std::max(need, ggml_cuda_argsort_scratch_fork(node, 0));                              break;
            case GGML_OP_SOFT_MAX:       need = std::max(need, ggml_cuda_soft_max_scratch_fork(node, 0));                             break;
            case GGML_OP_SUM:            need = std::max(need, ggml_cuda_sum_scratch_fork(node, 0));                                  break;
            case GGML_OP_MEAN:           need = std::max(need, ggml_cuda_mean_scratch_fork(node, 0));                                 break;
            case GGML_OP_CUMSUM:         need = std::max(need, ggml_cuda_cumsum_scratch_fork(node, 0));                               break;
            case GGML_OP_SOLVE_TRI:      need = std::max(need, ggml_cuda_solve_tri_scratch_fork(node, 0));                            break;
            case GGML_OP_SSM_SCAN:       need = std::max(need, ggml_cuda_ssm_scan_scratch_fork(node, 0));                             break;
            case GGML_OP_CONV_2D:        need = std::max(need, ggml_cuda_conv2d_scratch_fork(node, 0));                               break;
            case GGML_OP_CONV_3D:        need = std::max(need, ggml_cuda_conv3d_scratch_fork(node, 0));                               break;
            case GGML_OP_CUSTOM: {       // upstream's internal ops (ggml_custom_4d with an id): the grouped top-k rows takes pool memory
                const char * id = ggml_internal_op_id(node);
                if (id && strcmp(id, "ggml_internal_top_k_rows") == 0) { need = std::max(need, ggml_cuda_top_k_rows_scratch_fork(node)); }
                break;
            }
            default:                                                                                                                   break;
        }
    }
    if (prev >= 0) {
        ggml_cuda_set_device(prev);
    }
    bool has_mm = false;
    for (int i = 0; i < n && !has_mm; ++i) { has_mm = nodes[i]->op == GGML_OP_MUL_MAT || nodes[i]->op == GGML_OP_MUL_MAT_ID; }
    if (has_mm && ggml_cuda_q8_reuse_on()) {
        need += GGML_PAD(Q8R_BUF_BYTES, 256);   // the q8 reuse slots stay taken under every node of the graph
    }
    if (n > 1) {   // the side streams' pieces stay at the top of the region until the streams are joined (ggml_cuda_pool_scratch_side), in a graph the plan may split
        need += ggml_stream_side_room(ggml_cuda_streams_fork(), side, ggml_cuda_stream_node_max_fork(nodes, n));
    }
    return need;
}
static size_t ggml_backend_cuda_node_scratch_fork(int device, const ggml_tensor * node) {
    return ggml_backend_cuda_nodes_scratch_fork(device, &node, 1);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            // fork: graph_optimize gave this gate/up no memory (a view of its GLU, ggml_cuda_fusion_add_alloc_deps) for a fused kernel that did not run
            GGML_ASSERT(!(dst->view_src && dst->view_src->op == GGML_OP_GLU) && "gate/up aliased to the GLU but not fused");
            ggml_cuda_op_mul_mat(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT: {
            static const int rep_fa = getenv("GGML_CUDA_DENSE_REPEAT") ? std::max(1, atoi(getenv("GGML_CUDA_DENSE_REPEAT"))) : 1;
            const int n_rep = dst->src[0]->ne[1] >= 32 ? rep_fa : 1;
            for (int r = 0; r < n_rep; ++r) { ggml_cuda_flash_attn_ext(ctx, dst); }
        } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_MOE_BELL:
            ggml_cuda_op_moe_bell(ctx, dst);
            break;
        case GGML_OP_MOE_ROWS:
            ggml_cuda_op_moe_rows(ctx, dst);
            break;
        case GGML_OP_REL_BIAS_MASK:
            ggml_cuda_op_rel_bias_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        // fork: the shapes behind the failure (DeepSeek 64k, 2026-11-08: "CONCAT failed: invalid argument" with nothing to tell which concat of the graph it was)
        for (int s = -1; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * t = s < 0 ? dst : dst->src[s];
            if (!t) { continue; }
            GGML_LOG_ERROR("  %s %s %s ne [%lld,%lld,%lld,%lld] nb [%zu,%zu,%zu,%zu] data %p buffer %s\n", s < 0 ? "dst" : "src", t->name, ggml_type_name(t->type),
                    (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->nb[0], t->nb[1], t->nb[2], t->nb[3], t->data,
                    t->buffer ? ggml_backend_buffer_name(t->buffer) : "none");
        }
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_no_recording_fork(ggml_backend_t backend, bool on);
static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_no_recording_fork(backend, false);   // the next backend may get this one's address
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);   // fork: the stream is this card's; code before it can leave another card current (2-card sim start: "invalid argument", lmdiag1 2026-12-03)
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (buf->buft != ggml_backend_cuda_buffer_type(cuda_ctx->device)) {
        // says which tensor went to which card (a prompt batch with the expert matmuls pinned to the layers' owners broke here)
        GGML_LOG_ERROR("%s: tensor '%s' is in buffer type %s, the stream belongs to %s\n", __func__, tensor->name, ggml_backend_buft_name(buf->buft), cuda_ctx->name.c_str());
    }
    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_link_use * lu = ggml_cuda_h2d_pace(cuda_ctx->stream(), cuda_ctx->device, size);
    ggml_cuda_dma(cuda_ctx->stream(), cuda_ctx->device, (char *) tensor->data + offset, size, tensor->name, [&] {
        // one copy, not inline pieces: this path carries the expert uploads, nothing waits for them piece by piece (35B, 0.281 MiB tensors in 64 KiB pieces: link 17 -> 13 GB/s, a 1.5 s pass 117 ms longer)
        const cudaError_t e = cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream());
        if (e != cudaSuccess) {   // which tensor: the bare CUDA_CHECK line names none (2-card sim start, lmpick4 2026-12-03)
            GGML_LOG_ERROR("%s: tensor '%s' (%s, buffer %s, data %p, offset %zu, size %zu, nbytes %zu, host %p) on %s\n", __func__, tensor->name, ggml_op_desc(tensor),
                    ggml_backend_buffer_name(buf), tensor->data, offset, size, ggml_nbytes(tensor), data, cuda_ctx->name.c_str());
        }
        CUDA_CHECK(e);
    });
    ggml_cuda_link_end(cuda_ctx->stream(), lu);
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);   // fork: the stream is this card's; code before it can leave another card current (2-card sim start: "invalid argument", lmdiag1 2026-12-03)
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);   // fork (bug-log 54): this card's stream; code before can leave another card current (test-cuda-device-fork)
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_link_use * lu = ggml_cuda_h2d_pace(cuda_ctx->stream(), cuda_ctx->device, size * n_copies);   // fork: the cache's ring uploads its experts here (cs_copy): counted and paced as every other upload
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
    ggml_cuda_link_end(cuda_ctx->stream(), lu);
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);   // fork (bug-log 54): this card's stream; code before can leave another card current (test-cuda-device-fork)
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

// ---- fork: copy between two cards in two halves through pinned host memory ---------------------------------------------------------------------------------
// The stock copy is one cudaMemcpyPeerAsync queued on the SOURCE card's compute stream. Without peer-to-peer in the driver (the normal case on consumer cards) the
// driver stages it through host memory itself, and the whole thing, read from the source AND write into the destination over the destination's link, occupies the
// source's stream. A fast card that hands a tensor to a card on a slow link then does nothing until the slow link has taken it: nsys, OLMoE 3.4k tokens, x16 -> x4,
// 28 MB of hidden state: 5.8 ms per layer with no kernel on the x16, although the x16 needs 1.1 ms to give the bytes away.
// Here the two halves are separate copies on separate streams:
//     read   device -> pinned host block   on the SOURCE's compute stream   (stream order: after the tensor's producer, before anything that may reuse its memory)
//     write  pinned host block -> device   on the DESTINATION's compute stream (stream order: after everything queued on that card, so no wait for its tail is
//                                          needed; it waits on the device for the read's event)
// Each card is busy only for its own half at its own link rate, and neither stream ever waits for the other card except the destination for data it needs anyway.
// Host blocks: a ring per (source, destination) pair, any number of cards. A block is reused only after the write that read it (its event; the next read into the
// block waits for it on the device). Small tensors (ids, router weights, up to 1 MiB) rotate through 16 blocks, large ones (a hidden state) through 4 (8 once
// that many are on their way at a time, ggml_backend_cuda_xcopy_ahead) that grow to
// the largest tensor seen, so in steady state the awaited write is several layers old and the wait is free. Memory: 16 MiB + 4 x the largest tensor per pair that
// is used. GGML_CUDA_XCOPY=peer restores the single peer copy (and the scheduler's wait for the destination's tail).
struct ggml_cuda_xstage_block {
    void *      host     = nullptr;
    void *      dev      = nullptr;   // the block as the cards address it (mapped pinned memory), nullptr: the write half is a copy-engine upload
    size_t      cap      = 0;
    bool        mapped   = false;     // anonymous memory registered with the driver (released with cudaHostUnregister + munmap), else cudaHostAlloc
    cudaEvent_t d2h_done = nullptr;   // on the source stream, after the read into the block
    cudaEvent_t h2d_done = nullptr;   // on the destination stream, after the write from the block
    bool        used     = false;
    const ggml_tensor * early = nullptr;   // the tensor whose read half is queued already (ggml_backend_cuda_xcopy_ahead), waiting for its write half
    size_t      early_n  = 0;
    const void * landed  = nullptr;        // and where its write half is queued to already
};
static const int    GGML_CUDA_XSTAGE_N_SMALL = 16;
static const int    GGML_CUDA_XSTAGE_N_BIG   = 8;   // large tensors crossing a pair of cards per layer and direction (hidden states, partial sums): four blocks (n_big) keep the awaited write a layer old
static const size_t GGML_CUDA_XSTAGE_SMALL   = 1u << 20;
struct ggml_cuda_xstage_ring {
    ggml_cuda_xstage_block small[GGML_CUDA_XSTAGE_N_SMALL];
    ggml_cuda_xstage_block big[GGML_CUDA_XSTAGE_N_BIG];
    unsigned cur_small = 0, cur_big = 0;
    int      n_big = 4;   // blocks of `big` in turn. All of them when half are held by tensors sent ahead: a card that is a layer ahead of the other has two layers of keys and values on their way
    std::vector<ggml_cuda_xstage_block> retired;   // blocks a bigger one replaced inside a pass: freed by ggml_cuda_xstage_reap (a card's synchronize), never in the copy
};
static std::mutex            g_xstage_mu;
static ggml_cuda_xstage_ring g_xstage[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES];
static std::atomic<int>      g_xstage_n_retired{0};

// The write half of the staged copy is a KERNEL on the destination card that reads the pinned host block over PCIe (zero-copy), not an upload on the copy
// engine. A card's uploads run one after the other on its copy engine, first in, first out, and the prefetch ring queues the next layers' expert uploads there
// early: a hand-off of a few MB that needed the engine waited behind them (nsys, GLM-5.3-Flash 8k, dense split: a 14.8 MB partial sum for the x4 card waited
// 130 ms behind three 278 MB expert uploads, the x16's router input 55 ms behind three 515 MB ones; the cards waited 198 and 239 ms of a 301 ms layer). Kernel
// reads share the link with the uploads but never wait for them. GGML_CUDA_XCOPY_ZC=0 writes with the copy engine as before.
static __global__ void k_xstage_read16(uint4 * __restrict__ dst, const uint4 * __restrict__ src, const size_t n16) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = __ldcv(src + i);   // uncached: the block is reused, a stale line must never be read
    }
}
static __global__ void k_xstage_read1(uint8_t * __restrict__ dst, const uint8_t * __restrict__ src, const size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = __ldcv(src + i);   // uncached like the 16-byte path: a volatile load does not stop the card from serving a stale line of the reused block
    }
}
static bool ggml_cuda_xstage_zc_on() {
    static const bool on = !(getenv("GGML_CUDA_XCOPY_ZC") && atoi(getenv("GGML_CUDA_XCOPY_ZC")) == 0);
    return on;
}
static void ggml_cuda_xstage_read(void * dst, const void * src_dev, size_t n, cudaStream_t stream) {
    if (n == 0) return;   // a card with no tokens in this pass (--moe dense-split=1 on a prompt the first card takes whole): zero bytes, and a grid of 0 blocks is "invalid argument"
    const int threads = 256;
    if ((((uintptr_t) dst | (uintptr_t) src_dev) & 15) == 0 && n >= 16) {
        const size_t n16 = n / 16;
        const int blocks = (int) std::min<size_t>(2048, (n16 + threads - 1) / threads);
        k_xstage_read16<<<blocks, threads, 0, stream>>>((uint4 *) dst, (const uint4 *) src_dev, n16);
        if (n % 16) {
            k_xstage_read1<<<1, threads, 0, stream>>>((uint8_t *) dst + n16 * 16, (const uint8_t *) src_dev + n16 * 16, n % 16);
        }
    } else {
        const int blocks = (int) std::min<size_t>(2048, (n + threads - 1) / threads);
        k_xstage_read1<<<blocks, threads, 0, stream>>>((uint8_t *) dst, (const uint8_t *) src_dev, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

// a graph's input read out of host memory by the card itself, in stream order (ggml_backend_tensor_set_input_fork, ggml-backend.cpp). false: the memory is not pinned, or not mapped for this card
static bool ggml_backend_cuda_read_host(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED(backend); GGML_UNUSED(tensor); GGML_UNUSED(data); GGML_UNUSED(offset); GGML_UNUSED(size);
    return false;   // no host-mapped pinned memory there (as moe-bell.cu)
#else
    if (!ggml_backend_is_cuda(backend) || !ggml_cuda_xstage_zc_on()) { return false; }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
#if !defined(GGML_USE_HIP)
    // where the driver lets a card read pageable memory it gives an address for that too: a kernel then waits for the pages one by one (1.5 GB/s, the copy engine 16)
    cudaPointerAttributes pa = {};
    if (cudaPointerGetAttributes(&pa, data) != cudaSuccess || pa.type != cudaMemoryTypeHost) {
        (void) cudaGetLastError();
        static std::atomic<int> said{0};
        if (size >= (1u << 20) && said.fetch_add(1) < 8) {   // the hook on malloc counts only beside a RAM pool: a model without one said nothing (2026-12-28)
            GGML_LOG_WARN("%s: SLOW: input '%s' (%.1f MiB) for %s lies in pageable memory, not in a pinned buffer\n", __func__, tensor->name, size / 1048576.0, cuda_ctx->name.c_str());
        }
        return false;
    }
#endif
    void * at = nullptr, * end = nullptr;   // the card's addresses of both ends: one input lies in one registration
    if (cudaHostGetDevicePointer(&at, (void *) data, 0) != cudaSuccess || cudaHostGetDevicePointer(&end, (char *) data + size - 1, 0) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (at == nullptr || (char *) end != (char *) at + size - 1) { return false; }
    char * dst = (char *) tensor->data + offset;
    ggml_cuda_link_use * lu = ggml_cuda_link_begin(cuda_ctx->stream(), cuda_ctx->device, 0, size);
    ggml_cuda_dma(cuda_ctx->stream(), cuda_ctx->device, dst, size, tensor->name, [&] { ggml_cuda_xstage_read(dst, at, size, cuda_ctx->stream()); });
    ggml_cuda_link_end(cuda_ctx->stream(), lu);
    return true;
#endif
}

static bool ggml_cuda_xstage_on() {
    static const bool on = !(getenv("GGML_CUDA_XCOPY") && strcmp(getenv("GGML_CUDA_XCOPY"), "peer") == 0);
    return on;
}

GGML_FORK_API void ggml_backend_xstage_pin_add_fork(uint64_t us);   // ggml-backend.cpp (no header edit): pin time, read by moe_mirror_fill

// the two halves of the staged copy: the read of the source card into the block, the write into the destination card. Each on its card's compute stream, or on a stream of its own beside the
// kernels (ggml_backend_cuda_xcopy_ahead)
static void ggml_cuda_xstage_send(ggml_backend_cuda_context * ctx_src, ggml_cuda_xstage_block & e, const void * src_data, size_t n, cudaStream_t stream) {
    ggml_cuda_set_device(ctx_src->device);
    if (e.used) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, e.h2d_done, 0));   // the previous user of this block has written it out
    }
    ggml_cuda_link_use * lu = ggml_cuda_link_begin(stream, ctx_src->device, 1, n);   // the two halves cross both cards' links (--moe simlink)
    CUDA_CHECK(cudaMemcpyAsync(e.host, src_data, n, cudaMemcpyDeviceToHost, stream));
    ggml_cuda_link_end(stream, lu);
    CUDA_CHECK(cudaEventRecord(e.d2h_done, stream));
}
static void ggml_cuda_xstage_write(ggml_backend_cuda_context * ctx_dst, ggml_cuda_xstage_block & e, void * dst_data, size_t n, cudaStream_t stream) {
    ggml_cuda_set_device(ctx_dst->device);
    CUDA_CHECK(cudaStreamWaitEvent(stream, e.d2h_done, 0));
    ggml_cuda_link_use * lu = ggml_cuda_link_begin(stream, ctx_dst->device, 0, n);
    if (e.dev != nullptr && stream == ctx_dst->stream()) {
        ggml_cuda_xstage_read(dst_data, e.dev, n, stream);   // zero-copy: the destination card reads the block itself, the copy engine stays with the uploads
    } else {   // beside the kernels only the copy engine: a kernel would wait for room between theirs
        ggml_cuda_dma(stream, ctx_dst->device, dst_data, n, "xstage", [&] { CUDA_CHECK(cudaMemcpyAsync(dst_data, e.host, n, cudaMemcpyHostToDevice, stream)); });
    }
    ggml_cuda_link_end(stream, lu);
    CUDA_CHECK(cudaEventRecord(e.h2d_done, stream));
    e.used = true;
}

// the copy of a tensor whose read half is queued already, right behind its producer: what is left of it. False: it is not on its way
static bool ggml_cuda_xstage_take(ggml_backend_cuda_context * ctx_src, ggml_backend_cuda_context * ctx_dst, void * dst_data, size_t n, const ggml_tensor * id) {
    std::lock_guard<std::mutex> lk(g_xstage_mu);
    for (auto & b : g_xstage[ctx_src->device][ctx_dst->device].big) {
        if (id == nullptr || b.early != id || b.early_n != n) { continue; }
        // what the source card gets from here on may use the tensor's memory again
        ggml_cuda_set_device(ctx_src->device);
        CUDA_CHECK(cudaStreamWaitEvent(ctx_src->stream(), b.d2h_done, 0));
        if (b.landed != nullptr) {
            GGML_ASSERT(b.landed == dst_data);
            ggml_cuda_set_device(ctx_dst->device);
            CUDA_CHECK(cudaStreamWaitEvent(ctx_dst->stream(), b.h2d_done, 0));
        } else {
            ggml_cuda_xstage_write(ctx_dst, b, dst_data, n, ctx_dst->stream());
        }
        b.early = nullptr;
        b.landed = nullptr;
        return true;
    }
    return false;
}

// one piece through one ring slot; false: no pinned memory for the block
static bool ggml_cuda_xstage_copy1(ggml_backend_cuda_context * ctx_src, ggml_backend_cuda_context * ctx_dst, const void * src_data, void * dst_data, size_t n) {
    std::lock_guard<std::mutex> lk(g_xstage_mu);
    ggml_cuda_xstage_ring & R = g_xstage[ctx_src->device][ctx_dst->device];
    const bool small = n <= GGML_CUDA_XSTAGE_SMALL;
    if (!small) {
        for (int k = 0; k < R.n_big && R.big[R.cur_big % R.n_big].early; ++k) { R.cur_big++; }   // a block that holds a sent tensor is not free
    }
    const unsigned slot = small ? R.cur_small++ % GGML_CUDA_XSTAGE_N_SMALL : R.cur_big++ % R.n_big;
    ggml_cuda_xstage_block & e = small ? R.small[slot] : R.big[slot];
    if (!small && e.cap < n) {
        // fork: a new big block is pinned host memory taken in the middle of a request, beside ~100 GiB of pinned weights, and that pin can stall in kernel
        // reclaim for minutes (GLM 14k prompt 2026-11-03: main thread in cudaHostRegister, wchan reclaim_throttle, then the driver's "Cannot map memory").
        // The ring pointer runs on between requests, so request 2 reached slots request 1 never filled. A slot too small for this tensor first takes the
        // oldest block that is big enough and already written out: no new pin and no wait. A new block is pinned only when no such block exists.
        ggml_cuda_set_device(ctx_dst->device);
        for (int k = 1; k < R.n_big; ++k) {
            ggml_cuda_xstage_block & o = R.big[(slot + k) % R.n_big];
            if (o.cap < n || o.early) { continue; }
            const cudaError_t q = o.used ? cudaEventQuery(o.h2d_done) : cudaSuccess;
            if (q == cudaErrorNotReady) { (void) cudaGetLastError(); continue; }
            CUDA_CHECK(q);
            std::swap(e, o);
            break;
        }
    }
    if (e.cap < n && e.host != nullptr) {
        // the block grows (a longer batch than any before). The old one is retired with its events, not freed here: unregistering pinned memory drains the cards' queues,
        // 72-150 ms of the scheduler thread each, 9 in one Qwen3.8 12k request whose expert trial moved bigger hand-offs (nsys 2026-11-14: both cards idle 56 and
        // 72 ms). ggml_cuda_xstage_reap frees it at a card's synchronize, once its last read and write are done.
        R.retired.push_back(e);
        g_xstage_n_retired.fetch_add(1);
        e = ggml_cuda_xstage_block();
    }
    if (e.d2h_done == nullptr) {
        ggml_cuda_set_device(ctx_src->device);
        CUDA_CHECK(cudaEventCreateWithFlags(&e.d2h_done, cudaEventDisableTiming));
        ggml_cuda_set_device(ctx_dst->device);
        CUDA_CHECK(cudaEventCreateWithFlags(&e.h2d_done, cudaEventDisableTiming));
    }
    if (e.cap < n) {
        const size_t cap = small ? GGML_CUDA_XSTAGE_SMALL : GGML_PAD(n, (size_t) 2 << 20);
        ggml_cuda_set_device(ctx_src->device);
        const int64_t t_pin = ggml_time_us();   // the whole pin (THP register or the cudaHostAlloc fallback), counted in ggml_backend_xstage_pin_add_fork
        // every block is pinned RAM outside the pool: the pool gives its bytes first, so the free RAM does not drop by the pin. Small blocks too (bug-log 40:
        // 14-16 of them, 1 MiB each, plus the driver's own mapping around each, were 41-57 MiB outside the account at a Qwen4 8 GB request's end)
        // Floor-aware (bug-log 47): the pool gives only the part the RAM over the floor does not cover; a full ask freed a whole pool chunk (up to 1 GiB) for a
        // 1 MiB block. Asked: the thread is marked whatever the block's size (the driver maps more than the block), inside the account with the driver's
        // mapping made inside cudaHostAlloc (ggml-outside-fork.h)
        size_t pool_gave = 0;
        const bool asked = ggml_backend_host_ask_pinned_fork(cap, &pool_gave);
#ifdef __linux__
        // A large block is anonymous memory on transparent huge pages, registered with the driver: cudaHostAlloc pins about 1.3 GiB/s, so the 524 MB residual
        // stream of GLM-5.3-Flash cost 0.4 s of a 14 s prompt pass the first time it crossed the cards (nsys: one layer 430 ms longer); registered huge pages
        // pin several times faster (see ggml_cuda_host_malloc_registered). cudaHostAlloc stays the fallback and the path for small blocks.
        if (!small) {
            const int64_t t0 = ggml_time_us();
            void * p = ggml_cuda_area_map(cap, (size_t) 2 << 20, cap);
            if (p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                // huge pages only while free 2 MiB blocks cover the block: past them every huge page needs compaction, which stalls beside the pinned weights
                (void) madvise(p, cap, ggml_cuda_free_huge_bytes() >= 2 * cap ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#else
                (void) madvise(p, cap, MADV_HUGEPAGE);
#endif
                // populated and locked in one step, unlocked once registered: a populated page left unlocked until the register can be swapped out first and
                // swapped back in by the register under reclaim throttling (see ggml_cuda_register_chunked). Without the lock (RLIMIT_MEMLOCK) a memset populates.
                const bool locked = mlock(p, cap) == 0;
                // not locked (RLIMIT_MEMLOCK): no fill at all, the register faults the pages in and pins them in one step (a fill first leaves them swappable)
                if (cudaHostRegister(p, cap, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
                    e.host = p; e.mapped = true;
                    if (locked) { munlock(p, cap); }
                } else {
                    (void) cudaGetLastError();
                    ggml_cuda_area_unmap(p);
                }
            }
            // one line per new big block (a handful per process): a slow pin here is the mid-request stall above, visible in the server log
            GGML_LOG_WARN("%s: new %.0f MiB staging block CUDA%d -> CUDA%d slot %u: %s in %.2f s, the RAM pool gave %.0f MiB for it first\n", __func__, cap / 1048576.0,
                          ctx_src->device, ctx_dst->device, slot, e.host ? "pinned" : "pin failed", (ggml_time_us() - t0) / 1e6, pool_gave / 1048576.0);
        }
#endif
        // portable: pinned for every CUDA context, the two cards read and write the same block
        const bool pinned_now = e.host == nullptr && ggml_cuda_host_alloc_mapped_fork(&e.host, cap, nullptr) == cudaSuccess;   // asked above: not twice
        const bool pin_ok = e.host != nullptr;
        if (pinned_now) { ggml_pheap_outside_note_fork(e.host, cap); }   // the driver's pages: no mmap hook sees them
        if (asked) { ggml_pheap_lent_fork(false); }
        // a pin is a one-time cost of the process (the block stays), not of the copy that needed it: counted apart so the fill cost learns the copy alone
        ggml_backend_xstage_pin_add_fork((uint64_t) (ggml_time_us() - t_pin));
        if (!pin_ok) {
            (void) cudaGetLastError();
            e.host = nullptr;
            return false;
        }
        e.cap = cap;
        // the address the destination card reads the block at (with unified addressing the same pointer, asked for anyway)
        e.dev = nullptr;
        if (ggml_cuda_xstage_zc_on()) {
            ggml_cuda_set_device(ctx_dst->device);
            void * d = nullptr;
            if (cudaHostGetDevicePointer(&d, e.host, 0) == cudaSuccess) { e.dev = d; } else { (void) cudaGetLastError(); }
        }
    }
    ggml_cuda_xstage_send(ctx_src, e, src_data, n, ctx_src->stream());
    ggml_cuda_xstage_write(ctx_dst, e, dst_data, n, ctx_dst->stream());
    return true;
}

// fork: a big tensor crosses in pieces through the ring when a new pin would take more than the RAM allows (bug-log #470; the rule and its reasons:
// xstage-piece-fork.h). Each slot waits only for its own previous piece, so a piece's upload overlaps the next one's download.
#include "xstage-piece-fork.h"
GGML_FORK_API size_t ggml_rampool_block_max_fork(void);   // ggml-rampool-fork.cpp: the RAM pool's largest block (0: no pool)
GGML_FORK_API void ggml_xstage_count_fork(size_t bytes, size_t pieces, uint64_t issue_us, int ok);   // ggml-backend.cpp: per-request counters
GGML_FORK_API int  ggml_xstage_trace_fork(void);                                                    // ggml-backend.cpp: -dbg trace (log letter h)
// false: a piece found no pinned memory (the caller falls back to the peer copy of the whole tensor)
// id: the tensor when its own bytes cross (its halves may be on their way already), else NULL
static bool ggml_cuda_xstage_copy(ggml_backend_cuda_context * ctx_src, ggml_backend_cuda_context * ctx_dst, const void * src_data, void * dst_data, size_t n, const ggml_tensor * id) {
    if (ggml_cuda_xstage_take(ctx_src, ctx_dst, dst_data, n, id)) {
        ggml_xstage_count_fork(n, 1, 0, 1);
        return true;
    }
    size_t piece = n;
    if (n > GGML_CUDA_XSTAGE_SMALL) {
        int    n_big = 0;
        size_t ring_min = SIZE_MAX;   // what every slot holds: the ring turns slots and a busy block cannot be borrowed, so a piece past it may pin
        {
            std::lock_guard<std::mutex> lk(g_xstage_mu);
            const ggml_cuda_xstage_ring & R = g_xstage[ctx_src->device][ctx_dst->device];
            n_big = R.n_big;
            for (int k = 0; k < n_big; ++k) { ring_min = std::min(ring_min, R.big[k].cap); }
        }
        if (n > ring_min) {   // a piece past what every slot holds: what the RAM allows now (a meminfo read, tens of us against a copy of milliseconds)
            const size_t unit = ggml_rampool_block_max_fork();
            piece = std::max(xstage_piece(n, ring_min, unit, unit ? ggml_backend_host_over_floor_fork() : 0, 2 * n_big), GGML_CUDA_XSTAGE_SMALL + 1);
            if (piece < n && piece > ring_min) {   // the decision's line, only when a new block is pinned for it (once per slot and size, not per copy)
                GGML_LOG_WARN("%s: %.0f MiB CUDA%d -> CUDA%d crosses in pieces of %.0f MiB (RAM pool block %.1f MiB, smallest staging block %.0f MiB)\n", __func__,
                              n / 1048576.0, ctx_src->device, ctx_dst->device, piece / 1048576.0, unit / 1048576.0, ring_min / 1048576.0);
            }
        }
    }
    const int64_t t0 = ggml_time_us();
    const size_t n_pieces = (n + piece - 1) / piece;
    for (size_t off = 0; off < n; off += piece) {
        const size_t m = std::min(piece, n - off);
        if (!ggml_cuda_xstage_copy1(ctx_src, ctx_dst, (const char *) src_data + off, (char *) dst_data + off, m)) {
            ggml_xstage_count_fork(n, n_pieces, (uint64_t) (ggml_time_us() - t0), 0);
            if (ggml_xstage_trace_fork()) { GGML_LOG_WARN("xstage: %.1f MiB CUDA%d -> CUDA%d: no pinned memory for a piece, the peer copy takes it\n", n / 1048576.0, ctx_src->device, ctx_dst->device); }
            return false;   // the peer copy redoes the whole tensor: pieces already queued write the same bytes
        }
    }
    const uint64_t us = (uint64_t) (ggml_time_us() - t0);
    ggml_xstage_count_fork(n, n_pieces, us, 1);
    if (n_pieces > 1 && ggml_xstage_trace_fork()) {
        GGML_LOG_WARN("xstage: %.1f MiB CUDA%d -> CUDA%d in %zu pieces of %.1f MiB, %llu us to issue\n", n / 1048576.0, ctx_src->device, ctx_dst->device, n_pieces, piece / 1048576.0, (unsigned long long) us);
    }
    return true;
}

#include "rows-copy-fork.h"   // fork: ggml_cuda_rows_pitch / ggml_cuda_rows_copy_ok (tests/test-rows-copy-fork.cpp)
#include "chunk-ramp-fork.h"   // the first CUDA-graph chunks of a graph are short (ggml_cuda_ramp_first)

// the rows of a gappy view, on its own card, into the compact block at dst
static void ggml_cuda_rows_gather(cudaStream_t stream, char * dst, const ggml_tensor * src) {
    const ggml_cuda_rows_plan p = ggml_cuda_rows_plan_of(src);
    for (int64_t b = 0; b < p.n[1]; b++) {
        for (int64_t a = 0; a < p.n[0]; a++) {
            CUDA_CHECK(cudaMemcpy2DAsync(dst + a*p.dst_step[0] + b*p.dst_step[1], p.dst_pitch, (const char *) src->data + a*p.src_step[0] + b*p.src_step[1], p.pitch, p.width, (size_t) p.rows,
                                         cudaMemcpyDeviceToDevice, stream));
        }
    }
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    // fork: a gappy source view (a layer's K or V inside the token-major KV record) into a compact destination: only the rows cross, as one 2D copy
    // (the scheduler makes the destination compact; see ggml_backend_tensor_is_gappy)
    const bool rows_copy = ggml_cuda_rows_copy_ok(src, dst);
    if (!ggml_are_same_layout(src, dst) && !rows_copy) {
        return false;
    }

    if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        // fork: only right before a write of dst on the src stream; the two-half copy below writes dst on the dst stream itself, where stream order is
        // the whole protection, so the source card is not parked behind the destination card for it
        auto wait_dst = [&]() {
            if (!cuda_ctx_dst->copy_event) {
                ggml_cuda_set_device(cuda_ctx_dst->device);
                CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
                ggml_cuda_set_device(cuda_ctx_src->device);
            }
            CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));
        };

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        // rows are first gathered on the source card (a 2D copy with 1.5 KB rows is far too slow over the link), then the compact block crosses as one transfer
        ggml_cuda_set_device(cuda_ctx_src->device);
        ggml_cuda_pool_alloc<char> rows_tmp(cuda_ctx_src->pool());
        const void * sdata = src->data;
        if (rows_copy) {
            rows_tmp.alloc(ggml_nbytes(dst));
            ggml_cuda_rows_gather(cuda_ctx_src->stream(), rows_tmp.get(), src);
            sdata = rows_tmp.get();
        }
        if (src_physical == dst_physical) {
            wait_dst();
            ggml_cuda_dma(cuda_ctx_src->stream(), cuda_ctx_dst->device, dst->data, ggml_nbytes(dst), dst->name, [&] { CUDA_CHECK(cudaMemcpyAsync(dst->data, sdata, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream())); });
        } else {
            // fork: two halves through pinned host memory, each on its own card's stream (see ggml_cuda_xstage_copy); the events are queued there
            if (ggml_cuda_xstage_on() && ggml_cuda_xstage_copy(cuda_ctx_src, cuda_ctx_dst, sdata, dst->data, ggml_nbytes(dst), rows_copy ? nullptr : src)) {
                return true;
            }
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            wait_dst();
            ggml_cuda_link_use * lu_out = ggml_cuda_link_begin(cuda_ctx_src->stream(), cuda_ctx_src->device, 1, ggml_nbytes(dst));   // through both cards' links (--moe simlink)
            ggml_cuda_link_use * lu_in  = ggml_cuda_link_begin(cuda_ctx_src->stream(), cuda_ctx_dst->device, 0, ggml_nbytes(dst));
            ggml_cuda_dma(cuda_ctx_src->stream(), cuda_ctx_dst->device, dst->data, ggml_nbytes(dst), dst->name, [&] { CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, sdata, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream())); });
            ggml_cuda_link_end(cuda_ctx_src->stream(), lu_in);
            ggml_cuda_link_end(cuda_ctx_src->stream(), lu_out);
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        if (rows_copy) {
            ggml_cuda_rows_gather(cuda_ctx_src->stream(), (char *) dst->data, src);
        } else {
            ggml_cuda_dma(cuda_ctx_src->stream(), cuda_ctx_dst->device, dst->data, ggml_nbytes(dst), dst->name, [&] { CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream())); });
        }
    }
    return true;
}

// fork: what ggml_backend_cuda_cpy_tensor_async above takes from the SOURCE card's pool when the scheduler copies a split's input to another card: a gappy view
// (a layer's K or V inside the token-major KV record; the scheduler makes the destination compact, ggml_dup_tensor_layout) is gathered into one compact block on
// the source card first, ggml_nbytes(dst); every other copy takes nothing. Same tests as the copy. The expert pool lends it with the graph's scratch
// (ggml_backend_sched_node_max_dev); tests/test-scratch-fork.cpp copies such a view between two cards and checks the bytes.
static size_t ggml_backend_cuda_copy_scratch_fork(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, const ggml_tensor * dst) {
    if (backend_src == backend_dst || !ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return 0;
    }
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (!buf_src || !buf_dst || !ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return 0;
    }
    const ggml_backend_cuda_context        * cuda_ctx_src = (const ggml_backend_cuda_context *) backend_src->context;
    const ggml_backend_cuda_context        * cuda_ctx_dst = (const ggml_backend_cuda_context *) backend_dst->context;
    const ggml_backend_cuda_buffer_context * buf_ctx_src  = (const ggml_backend_cuda_buffer_context *) buf_src->context;
    const ggml_backend_cuda_buffer_context * buf_ctx_dst  = (const ggml_backend_cuda_buffer_context *) buf_dst->context;
    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
        return 0;
    }
    const bool rows_copy = ggml_cuda_rows_copy_ok(src, dst);
    return rows_copy ? ggml_nbytes(dst) : 0;
}

// fork: tells the scheduler which copies are written on the destination's own stream (the two-half copy above), so it does not wait for the destination card
// before them. The setter lives in ggml-backend.cpp and is declared here, not in a shared header (a header edit rebuilds every CUDA source).
extern "C" {
    typedef bool (*ggml_backend_xcopy_dst_ordered_t)(ggml_backend_t src, ggml_backend_t dst);
    GGML_API void ggml_backend_sched_set_xcopy_dst_ordered(ggml_backend_xcopy_dst_ordered_t fn);
    typedef bool (*ggml_backend_xcopy_ahead_t)(ggml_backend_t src, ggml_backend_t dst, const struct ggml_tensor * t, struct ggml_tensor * cpy);
    GGML_API ggml_backend_xcopy_ahead_t ggml_backend_sched_set_xcopy_ahead(ggml_backend_xcopy_ahead_t fn);
}
static bool ggml_backend_cuda_xcopy_dst_ordered(ggml_backend_t src, ggml_backend_t dst) {
    if (!ggml_cuda_xstage_on() || src == dst || !ggml_backend_is_cuda(src) || !ggml_backend_is_cuda(dst)) {
        return false;
    }
    const ggml_backend_cuda_context * s = (const ggml_backend_cuda_context *) src->context;
    const ggml_backend_cuda_context * d = (const ggml_backend_cuda_context *) dst->context;
    return ggml_cuda_get_physical_device(s->device) != ggml_cuda_get_physical_device(d->device);
}

// fork: the two halves of a big copy to dst, queued before the reader asks, each on a stream of its own beside its card's kernels (ggml_backend_sched_crossings, ggml-backend.cpp). cpy NULL: the read
// half, right behind the split that made t; else the write half into cpy, whose memory is free once the card has done what it has so far. Queued when the reader asks, both stood between the kernels:
// two cards that exchange rows sent them in turn (MiMo V2.6, 12032 tokens, two RTX 3090: 8.6 and 10.5 ms of a 107 ms layer, 2026-12-26), and still 12.8 of 93 ms a layer with the read half right
// behind its producer (Wan 2.2 14B, 14040 tokens, 2026-12-28). Only through a block that is big enough already, and at least half the ring stays free for copies in order.
// t NULL: forget what was sent and never asked for (a graph that ended early)
static void ggml_cuda_stream_behind(ggml_backend_cuda_context * ctx, cudaStream_t later) {   // later waits for what the compute stream has so far
    ggml_cuda_set_device(ctx->device);
    if (!ctx->copy_event) { CUDA_CHECK(cudaEventCreateWithFlags(&ctx->copy_event, cudaEventDisableTiming)); }
    CUDA_CHECK(cudaEventRecord(ctx->copy_event, ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(later, ctx->copy_event, 0));
}
static void ggml_cuda_xcopy_forget() {
    std::lock_guard<std::mutex> lk(g_xstage_mu);
    for (auto & row : g_xstage) { for (auto & R : row) { for (auto & b : R.big) {
        if (b.early) { CUDA_CHECK(cudaEventSynchronize(b.landed ? b.h2d_done : b.d2h_done)); }   // the block, and the memory it lands in, are free again
        b.early = nullptr; b.landed = nullptr;
    } } }
}
static bool ggml_backend_cuda_xcopy_ahead(ggml_backend_t src, ggml_backend_t dst, const ggml_tensor * t, ggml_tensor * cpy) {
    if (!t) {
        ggml_cuda_xcopy_forget();
        return true;
    }
    const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    const size_t n = ggml_nbytes(t);
    if (n <= GGML_CUDA_XSTAGE_SMALL || !buf || !ggml_backend_buffer_is_cuda(buf) || !ggml_backend_cuda_xcopy_dst_ordered(src, dst)) { return false; }
    ggml_backend_cuda_context * s = (ggml_backend_cuda_context *) src->context, * d = (ggml_backend_cuda_context *) dst->context;
    if (((ggml_backend_cuda_buffer_context *) buf->context)->device != s->device) { return false; }
    ggml_cuda_set_device(cpy ? d->device : s->device);
    // shortcut: the two last of the 8 streams a card can have. A graph's stream plan uses them only with GGML_CUDA_STREAMS=7 or 8 (4 unless set): what crosses then waits for its launches too
    cudaStream_t out = s->stream(s->device, GGML_CUDA_MAX_STREAMS - 1), in = d->stream(d->device, GGML_CUDA_MAX_STREAMS - 2);
    std::lock_guard<std::mutex> lk(g_xstage_mu);
    ggml_cuda_xstage_ring & R = g_xstage[s->device][d->device];
    if (cpy) {
        for (auto & b : R.big) {
            if (b.early != t || b.early_n != n || b.landed || ggml_nbytes(cpy) != n) { continue; }
            ggml_cuda_stream_behind(d, in);
            ggml_cuda_xstage_write(d, b, cpy->data, n, in);
            b.landed = cpy->data;
            return true;
        }
        return false;
    }
    int held = 0;
    for (const auto & b : R.big) { held += b.early != nullptr; if (b.early == t) { return false; } }
    if (held >= R.n_big / 2) {
        if (R.n_big == GGML_CUDA_XSTAGE_N_BIG) { return false; }
        R.n_big = GGML_CUDA_XSTAGE_N_BIG;
    }
    for (int k = 0; k < R.n_big; ++k) {   // the oldest free block first
        ggml_cuda_xstage_block & b = R.big[(R.cur_big + k) % R.n_big];
        if (b.early || b.cap < n || !b.d2h_done) { continue; }
        ggml_cuda_stream_behind(s, out);
        ggml_cuda_xstage_send(s, b, t->data, n, out);
        b.early = t; b.early_n = n;
        return true;
    }
    return false;
}

// fork: a time stamp in stream order (see ggml_sched_chain_stat in ggml-backend.cpp): a host function queued on the card's compute stream writes the wall clock
// when the stream gets there. It measures when a card reached a point of the graph, which the host thread cannot know (it issues work several layers ahead).
// The callback only stores eight bytes; the stream moves on at once.
extern "C" {
    typedef void (*ggml_backend_stamp_fn_t)(ggml_backend_t backend, int64_t * dst);
    GGML_API void ggml_backend_sched_set_stamp_fn(ggml_backend_stamp_fn_t fn);
    typedef bool (*ggml_backend_read_host_fn_t)(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_sched_set_read_host_fn(ggml_backend_read_host_fn_t fn);
}
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static void CUDART_CB ggml_cuda_stamp_cb(void * p) {
    *(int64_t *) p = ggml_time_us();
}
static void ggml_backend_cuda_stamp(ggml_backend_t backend, int64_t * dst) {
    if (!ggml_backend_is_cuda(backend)) {
        return;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), ggml_cuda_stamp_cb, dst));
}
#endif

// The hand-off blocks a bigger one replaced (ggml_cuda_xstage_copy): freed once the read into them (source card) and the write out of them (destination card) are done.
// Runs at a card's synchronize, between graphs, where unregistering pinned memory stalls no queued work.
static void ggml_cuda_xstage_reap(int restore_device) {
    std::lock_guard<std::mutex> lk(g_xstage_mu);
    for (int s = 0; s < GGML_CUDA_MAX_DEVICES; ++s) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            auto & v = g_xstage[s][d].retired;
            for (size_t i = 0; i < v.size(); ) {
                ggml_cuda_xstage_block & e = v[i];
                bool done = true;
                if (e.used) {
                    ggml_cuda_set_device(s);
                    const cudaError_t q0 = cudaEventQuery(e.d2h_done);
                    ggml_cuda_set_device(d);
                    const cudaError_t q1 = cudaEventQuery(e.h2d_done);
                    if (q0 == cudaErrorNotReady || q1 == cudaErrorNotReady) { (void) cudaGetLastError(); done = false; }
                    else { CUDA_CHECK(q0); CUDA_CHECK(q1); }
                }
                if (!done) { ++i; continue; }
#ifdef __linux__
                if (e.mapped) { CUDA_CHECK(cudaHostUnregister(e.host)); ggml_cuda_area_unmap(e.host); } else
#endif
                { ggml_pheap_outside_note_fork(e.host, 0); CUDA_CHECK(cudaFreeHost(e.host)); }
                ggml_cuda_set_device(s); CUDA_CHECK(cudaEventDestroy(e.d2h_done));
                ggml_cuda_set_device(d); CUDA_CHECK(cudaEventDestroy(e.h2d_done));
                v.erase(v.begin() + (ptrdiff_t) i);
                g_xstage_n_retired.fetch_sub(1);
            }
        }
    }
    ggml_cuda_set_device(restore_device);
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;
    ggml_cuda_set_device(cuda_ctx->device);   // fork (bug-log 54): this card's stream; code before can leave another card current (test-cuda-device-fork)

    ggml_cuda_internal_async_serve(*cuda_ctx);

    // dev (GGML_SYNC_BT=ms): the callers of every wait of that many ms or more, to stderr (which host wait keeps two cards from overlapping)
    static const int sync_bt_ms = getenv("GGML_SYNC_BT") ? atoi(getenv("GGML_SYNC_BT")) : 0;
    const int64_t sync_t0 = sync_bt_ms > 0 ? ggml_time_us() : 0;
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    if (sync_bt_ms > 0 && ggml_time_us() - sync_t0 >= (int64_t) sync_bt_ms * 1000) {
        fprintf(stderr, "GGML_SYNC_BT: CUDA%d waited %.1f ms\n", cuda_ctx->device, (ggml_time_us() - sync_t0) / 1000.0);
#ifdef __linux__
        void * bt[24];
        const int nbt = backtrace(bt, 24);
        backtrace_symbols_fd(bt, nbt, 2);
#endif
    }
    if (g_xstage_n_retired.load(std::memory_order_relaxed) > 0) { ggml_cuda_xstage_reap(cuda_ctx->device); }

    GGML_UNUSED(backend);
}


// the largest node the stream plan judges a graph by (ggml_stream_graph_may_split): views and nodes that write into another tensor left out; name: that node's
static size_t ggml_cuda_stream_node_max_fork(const ggml_tensor * const * nodes, int n, const char ** name) {
    size_t m = 0;
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * t = nodes[i];
        if (!ggml_cuda_is_view_or_noop(t) && t->view_src == nullptr && ggml_nbytes(t) > m) {
            m = ggml_nbytes(t);
            if (name) { *name = t->name; }
        }
    }
    return m;
}

// fork: the streams for a card's part of a decode graph (ggml-streams-fork.h): GGML_CUDA_STREAMS=2..4, 4 unless set.
static int ggml_cuda_streams_fork() {
#if defined(GGML_USE_HIP)
    // HIP: off unless asked. Radeon 780M on Windows (ROCm): Inkling 2 Mini's decode stopped after 2 tokens with the side streams (40 waits a chunk) and ran
    // with GGML_CUDA_STREAMS=0 (2026-11-26); not checked on other AMD cards
    static const int n = [] { const char * e = getenv("GGML_CUDA_STREAMS"); return e ? atoi(e) : 0; }();
#else
    static const int n = [] { const char * e = getenv("GGML_CUDA_STREAMS"); return e ? atoi(e) : 4; }();   // on by default (2026-11-19), GGML_CUDA_STREAMS=0 turns it off
#endif
    return n >= 2 ? std::min(n, GGML_STREAMS_MAX) : 0;   // the main stream and n - 1 beside it
}

// What a call of a graph launched: per launch its first node and every node it ran (a fusion runs several, some of them further on in the graph). Kept per
// card and graph from the last call that went node by node; the capture that follows plans its streams from it, with no second copy of the fusion rules.
struct ggml_cuda_stream_rec_fork {
    int n_nodes = 0;
    std::vector<int>              leader;
    std::vector<std::vector<int>> members;
    std::vector<std::vector<int>> also;   // nodes of an earlier launch whose work this one does: it reads what they read
};
static std::mutex g_cuda_stream_rec_mtx;
extern "C" GGML_API bool ggml_backend_dry_fork(void);   // ggml-backend.cpp: the preheat's dry calls (declared where used)
static std::map<std::pair<int, const void *>, ggml_cuda_stream_rec_fork> g_cuda_stream_recs;
static std::vector<cudaEvent_t> g_cuda_stream_events[GGML_CUDA_MAX_DEVICES];   // 0: a chunk's start, s: side stream s's join, GGML_STREAMS_MAX + k: behind the chunk's unit k
static_assert(Q8R_LANES >= GGML_STREAMS_MAX, "a q8 reuse lane per stream of the plan: a slot written on one stream is never read from another");

// may this node run beside the main chain? A pure op that writes memory of its own. Everything else stays on the main stream: an op that writes into a state
// tensor or in place (a view), one that meets the host (the bell), one with a hook of the expert cache (MUL_MAT_ID), the attention kernels and their indexers.
static bool ggml_cuda_stream_movable_fork(const ggml_tensor * t) {
    static const bool routed = [] { const char * e = getenv("GGML_CUDA_STREAMS_ROUTED"); return e && atoi(e) != 0; }();
    if (routed && t->op == GGML_OP_MOE_ROWS) {
        return true;   // writes the rows of its own `down` in place (a view of it): the unit's write range is that tensor, the plan orders it
    }
    if (t->view_src != nullptr) {
        return false;
    }
    // dev: GGML_CUDA_STREAMS_PIN=GET_ROWS+ffn_: these ops, and the nodes whose name starts so, stay on the main stream, to name the one whose memory the plan does not know
    static const std::vector<std::string> pin = [] {
        std::vector<std::string> v;
        const char * e = getenv("GGML_CUDA_STREAMS_PIN");
        for (std::string r = e ? e : ""; !r.empty(); ) {
            const size_t at = r.find('+');
            v.push_back(r.substr(0, at));
            r = at == std::string::npos ? "" : r.substr(at + 1);
        }
        return v;
    }();
    for (const std::string & w : pin) {
        if (!w.empty() && (w == ggml_op_name(t->op) || strncmp(t->name, w.c_str(), w.size()) == 0)) { return false; }
    }
    if (routed) {   // GGML_CUDA_STREAMS_ROUTED=1: the routed experts beside the shared expert and the dense work
        switch (t->op) {
            case GGML_OP_MUL_MAT_ID: case GGML_OP_MOE_BELL: case GGML_OP_SOFT_MAX: case GGML_OP_ARGSORT: case GGML_OP_TOP_K:
                return true;
            default:
                break;
        }
    }
    switch (t->op) {
        case GGML_OP_MUL_MAT: case GGML_OP_ADD: case GGML_OP_SUB: case GGML_OP_MUL: case GGML_OP_DIV: case GGML_OP_SCALE: case GGML_OP_UNARY: case GGML_OP_GLU:
        case GGML_OP_RMS_NORM: case GGML_OP_CONCAT: case GGML_OP_CONT: case GGML_OP_DUP: case GGML_OP_GET_ROWS: case GGML_OP_SUM_ROWS: case GGML_OP_CLAMP:
        case GGML_OP_SQR: case GGML_OP_SQRT:
            return true;
        default:
            return false;
    }
}

static ggml_stream_unit ggml_cuda_stream_unit_fork(const ggml_cgraph * cgraph, int leader, const std::vector<int> & members, const std::vector<int> & also) {
    ggml_stream_unit u;
    u.leader  = leader;
    u.movable = true;
    for (int m : members) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        u.movable = u.movable && ggml_cuda_stream_movable_fork(t);
        double bytes = 0.0;
        if (t->data != nullptr) {
            u.writes.push_back({ (uintptr_t) t->data, (uintptr_t) t->data + ggml_nbytes(t) });
            bytes = t->view_src ? 0.0 : (double) ggml_nbytes(t);   // a node that writes into another tensor (a KV row) has that tensor's size, not its work's
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = t->src[j];
            if (s == nullptr || s->data == nullptr) {
                continue;
            }
            // the expert cache's tensor spans the whole pool, with it the memory the graph itself is lent (whose blocks hold no expert then): not a range of the
            // plan, or every unit would wait for the experts. Its steps are apart, a block holds all of an expert's tensors. Experts without gaps are a tensor of
            // their own: a copy the scheduler made for this split lies in the graph's memory, and later nodes write there once the product has run
            // (MiniMax M3.1's shared expert: NaN). A plain product's first input is always a range: this graph may compute it
            if (j == 0 && (t->op == GGML_OP_MUL_MAT_ID ||
                           (t->op == GGML_OP_MUL_MAT && s->buffer && ggml_backend_buffer_get_usage(s->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS))) {
                // an expert's own rows, not nb[2]: the expert cache's views step by a block that holds all three of an expert's tensors (OLMoE: 3x the bytes,
                // the decode plan put the shared work on 2 side streams with 32 waits a chunk where the stock graph keeps 1 stream and 18)
                bytes += t->op == GGML_OP_MUL_MAT_ID && t->src[2] ? (double) ggml_row_size(s->type, s->ne[0]) * (double) s->ne[1] * (double) ggml_nelements(t->src[2])
                                                                  : (double) ggml_nbytes(s);
                if (t->op == GGML_OP_MUL_MAT_ID && !ggml_is_contiguous(s)) { continue; }
            }
            u.reads.push_back({ (uintptr_t) s->data, (uintptr_t) s->data + ggml_nbytes(s) });
        }
        // [TAG_CONVERT_SCRATCH] a norm's launch also writes a q8_1 copy of its output and the matvecs read that copy: no output and no src of any node.
        // Left out, a launch beside them had its output in the copy's memory: NemoChonk's shared expert, NaN with MTP (2026-12-21, test-streams-cuda-fork)
        if (const ggml_tensor * s = ggml_cuda_convert_scratch(t); s && s->data) {
            u.writes.push_back({ (uintptr_t) s->data, (uintptr_t) s->data + ggml_nbytes(s) });
        }
        if (const ggml_tensor * s = ggml_cuda_convert_read_fork(t); s && s->data) {
            u.reads.push_back({ (uintptr_t) s->data, (uintptr_t) s->data + ggml_nbytes(s) });
        }
        const float mem_us = (float) (bytes / 836e3);
        u.cost += 1.5f + mem_us;   // microseconds: a kernel's own latency, and the bytes it moves at a card's 836 GB/s
        u.fills = u.fills || mem_us > 1.5f;   // bound by the bus, not by its launch: it takes every SM for several waves and its end depends on what runs beside it
        if (t->op == GGML_OP_MOE_ROWS) {
            // the launch waits for the host's rows (bell). Costed at 1.5 us the plan kept the shared expert's tail (swiglu, down, gate, mul) behind
            // that wait (trace 2026-11-19: 30 us mean, p90 81 us).
            // shortcut: one fixed estimate (GGML_CUDA_STREAMS_ROWS_US, default 30 us), upgrade to the bell's measured wait per layer
            static const float rows_us = [] { const char * e = getenv("GGML_CUDA_STREAMS_ROWS_US"); return e ? (float) atof(e) : 30.0f; }();
            u.cost += rows_us;
        }
    }
    for (int m : also) {   // the routed experts' sum in the gated add's kernel (gated-add-fork.cu): the rows are read here, not where the sum was noted
        for (const ggml_tensor * s : cgraph->nodes[m]->src) {
            if (s && s->data) { u.reads.push_back({ (uintptr_t) s->data, (uintptr_t) s->data + ggml_nbytes(s) }); }
        }
    }
    if (u.writes.empty()) {
        u.movable = false;
    }
    return u;
}

void ggml_cuda_gated_add_again_fork();   // gated-add-fork.cu
#include "touch-check-fork.h"   // test: measures whether a launch touches only what the unit above names

#ifdef USE_CUDA_GRAPH
// fork: a captured kernel keeps the priority of the stream it was captured on (the side stream of the two-stream plan below the main one, common.cuh)
static cudaError_t ggml_cuda_graph_instantiate_fork(cudaGraphExec_t * x, cudaGraph_t g) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return cudaGraphInstantiateWithFlags(x, g, cudaGraphInstantiateFlagUseNodePriority);
#else
    return cudaGraphInstantiate(x, g, nullptr, nullptr, 0);
#endif
}

static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {
    // fork: the answer of a graph is kept under its uid (a reused ggml graph keeps its uid and its nodes): the look at every node below was 70 us of every
    // decode token before the launch (perf, Qwen3.8, 3,000 nodes, 2026-11-19). A few graphs alternate (a draft, the splits of a token): 8 answers a thread
    static thread_local struct { uint64_t uid; bool ok; } seen[8] = {};
    static thread_local int seen_next = 0;
    if (cgraph->uid != 0) {
        for (const auto & e : seen) { if (e.uid == (uint64_t) cgraph->uid) { return e.ok; } }
    }

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    if (cgraph->uid != 0) {
        seen[seen_next] = { (uint64_t) cgraph->uid, use_cuda_graph };
        seen_next = (seen_next + 1) % 8;
    }
    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

// fork: the scratch region (ggml_backend_cuda_scratch_fork) a CUDA graph was captured with. A captured kernel keeps the scratch address it got during the
// capture, and the expert pool moves the region whenever a graph's lend changes (the region starts where that graph's tensors end). A replay after such a move
// wrote its temporaries at the old place, over whatever lay there now: DeepSeek 4.1 with a DSpark draft broke every repeat request ~256 tokens in, at the step
// whose lend grew by one block (2026-10-28; fine with GGML_CUDA_DISABLE_GRAPHS=1). Neither test below saw it: a reused ggml graph (same uid) skips all checks,
// and the node properties hold no scratch address. The region each CUDA graph was captured with is kept here (no header change) and a replay with another
// region captures again; the uid fast path stays when the region is the same.
struct ggml_cuda_graph_scratch_fork { const char * base = nullptr; size_t cap = 0; };
// fork: --moe ledger. The CUDA graph cache reports each capture and each replay with the scratch region its kernels use; the expert cache logs it as pool
// offsets of the card (pool-ledger lines cuda-capture / cuda-replay), so fork/pool_ledger.py can flag a replay whose captured range is not lent to it any
// more (a stale address) without a debugger. nullptr (default): nothing is reported.
typedef void (*ggml_cuda_graph_hook_fork_t)(int device, const void * graph, const char * what, const void * base, size_t cap);
static ggml_cuda_graph_hook_fork_t g_cuda_graph_hook_fork = nullptr;
static void ggml_backend_cuda_set_graph_hook_fork(ggml_cuda_graph_hook_fork_t fn) { g_cuda_graph_hook_fork = fn; }
static std::mutex g_cuda_graph_scratch_mtx;
static std::unordered_map<const ggml_cuda_graph *, ggml_cuda_graph_scratch_fork> g_cuda_graph_scratch;
static ggml_cuda_graph_scratch_fork ggml_cuda_scratch_now_fork(const ggml_backend_cuda_context * ctx) {
    const ggml_cuda_scratch_region & s = g_cuda_scratch[ctx->device];
    if (s.base == nullptr || (s.owner != nullptr && s.owner != ctx)) { return {}; }   // this context's pool takes nothing from the region now
    return { s.base, s.cap };
}

// fork: GGML_CUDA_GRAPH_UID_CHECK=1. A graph whose uid matches its CUDA graph's is replayed without a look at its nodes (the fast path below). This check
// compares them anyway, as the slow path would, and names the nodes that changed under the same uid: the replay runs them with what the capture saw.
// =2: such a graph is captured again (the slow path), to see whether that cures what a run shows. Returns whether any node changed.
static bool ggml_cuda_graph_uid_check_fork(int device, const ggml_cuda_graph * graph, const ggml_cgraph * cgraph) {
    static std::atomic<int> said{0};
    if ((int) graph->node_props.size() != cgraph->n_nodes) {
        if (said.fetch_add(1) < 64) {
            GGML_LOG_WARN("%s: CUDA%d graph uid %llu replayed with %d nodes, captured with %zu\n", __func__, device, (unsigned long long) cgraph->uid,
                    cgraph->n_nodes, graph->node_props.size());
        }
        return true;
    }
    int n_changed = 0;
    char first[256] = "";
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        const ggml_cuda_graph::node_properties & p = graph->node_props[i];
        char what[200] = "";
        if (p.node.data != n->data) {
            snprintf(what, sizeof(what), "its data %p -> %p", p.node.data, n->data);
        } else if (p.node.op != n->op || memcmp(p.node.ne, n->ne, sizeof(n->ne)) != 0 || memcmp(p.node.nb, n->nb, sizeof(n->nb)) != 0) {
            snprintf(what, sizeof(what), "its op or shape");
        } else if (memcmp(p.node.op_params, n->op_params, sizeof(n->op_params)) != 0) {
            snprintf(what, sizeof(what), "its op params");
        } else {
            for (int j = 0; j < GGML_MAX_SRC && !what[0]; ++j) {
                const ggml_tensor * s  = n->src[j];
                const void *        sd = s ? s->data : nullptr;
                if (p.node_src_data_ptrs[j] != sd) {
                    snprintf(what, sizeof(what), "src %d (%s) data %p -> %p", j, s ? s->name : "-", p.node_src_data_ptrs[j], sd);
                } else if (s && (memcmp(p.node_src_ne[j], s->ne, sizeof(s->ne)) != 0 || memcmp(p.node_src_nb[j], s->nb, sizeof(s->nb)) != 0)) {
                    snprintf(what, sizeof(what), "src %d (%s) shape", j, s->name);
                }
            }
        }
        if (!what[0] && memcmp(&p.node, n, sizeof(ggml_tensor)) != 0) {
            snprintf(what, sizeof(what), "another field (flags %d -> %d, extra %p -> %p, view_offs %zu -> %zu)", p.node.flags, n->flags, p.node.extra, n->extra,
                    p.node.view_offs, n->view_offs);
        }
        if (what[0]) {
            if (n_changed++ == 0) { snprintf(first, sizeof(first), "node %d %s (%s): %s", i, n->name, ggml_op_desc(n), what); }
        }
    }
    if (n_changed > 0 && said.fetch_add(1) < 64) {
        GGML_LOG_WARN("%s: CUDA%d graph uid %llu replayed with %d of %d nodes changed since its capture, first %s\n", __func__, device,
                (unsigned long long) cgraph->uid, n_changed, cgraph->n_nodes, first);
    }
    return n_changed > 0;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    bool scratch_moved = false;
    {
        const ggml_cuda_graph_scratch_fork now = ggml_cuda_scratch_now_fork(cuda_ctx);
        std::lock_guard<std::mutex> lock(g_cuda_graph_scratch_mtx);
        ggml_cuda_graph_scratch_fork & was = g_cuda_graph_scratch[graph];
        scratch_moved = was.base != now.base || was.cap != now.cap;
        if (scratch_moved && graph->uid != 0 && getenv("GGML_CUDA_SCRATCH_DEBUG")) {
            GGML_LOG_WARN("%s: CUDA%d graph %p captured with scratch %p + %zu, region now %p + %zu: captured again\n", __func__, cuda_ctx->device,
                    (const void *) graph, (const void *) was.base, was.cap, (const void *) now.base, now.cap);
        }
        was = now;   // a moved region makes this call return true: the capture that follows takes the region as it is now
    }

    static const int uid_check = getenv("GGML_CUDA_GRAPH_UID_CHECK") ? atoi(getenv("GGML_CUDA_GRAPH_UID_CHECK")) : 0;   // fork: ggml_cuda_graph_uid_check_fork
    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid && !scratch_moved &&
        !(uid_check > 0 && ggml_cuda_graph_uid_check_fork(cuda_ctx->device, graph, cgraph) && uid_check >= 2)) {
        if (g_cuda_graph_hook_fork) {
            const ggml_cuda_graph_scratch_fork now = ggml_cuda_scratch_now_fork(cuda_ctx);
            g_cuda_graph_hook_fork(cuda_ctx->device, graph, "cuda-replay", now.base, now.cap);
        }
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        if (getenv("GGML_CUDA_GRAPH_WHY")) { GGML_LOG_WARN("%s: CUDA%d graph %p: node count %d -> %d\n", __func__, cuda_ctx->device, (const void *) graph, (int) graph->node_props.size(), cgraph->n_nodes); }   // dev
        res = true;
        // kept across requests, sized by the graph: asked of the RAM pool's door first (bug-log 40, t25: 11 MiB of it outside the pool's account)
        const bool asked = ggml_backend_host_ask_fork(sizeof(ggml_cuda_graph::node_properties) * (size_t) cgraph->n_nodes);
        graph->node_props.resize(cgraph->n_nodes);
        if (asked) { ggml_pheap_lent_fork(false); }
    }
    if (scratch_moved) {
        if (getenv("GGML_CUDA_GRAPH_WHY")) { GGML_LOG_WARN("%s: CUDA%d graph %p (%d nodes): scratch region moved\n", __func__, cuda_ctx->device, (const void *) graph, cgraph->n_nodes); }   // dev
        res = true;   // fork: see ggml_cuda_graph_scratch_fork
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        // [TAG_CONVERT_SCRATCH] the scratch is not a src of any node, but the captured kernels use its data
        if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(cgraph->nodes[i])) {
            prop.extra_data = scratch->data;
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            // dev (GGML_CUDA_GRAPH_WHY=1): the first node whose properties changed and which of them, per call that is captured again
            static const bool why = getenv("GGML_CUDA_GRAPH_WHY") != nullptr;
            if (why && !res) {
                const ggml_tensor & a = graph->node_props[i].node;
                const ggml_tensor & b = prop.node;
                int sj = -1;
                for (int j = 0; j < GGML_MAX_SRC && sj < 0; ++j) {
                    if (graph->node_props[i].node_src_data_ptrs[j] != prop.node_src_data_ptrs[j] || memcmp(graph->node_props[i].node_src_ne[j], prop.node_src_ne[j], sizeof(prop.node_src_ne[j])) != 0) { sj = j; }
                }
                GGML_LOG_WARN("%s: CUDA%d graph %p (%d nodes): node %d %s '%s' changed:%s%s%s%s%s%s src %d (%s '%s' data %p -> %p)\n", __func__, cuda_ctx->device, (const void *) graph,
                        cgraph->n_nodes, i, ggml_op_name(b.op), b.name, a.op != b.op ? " op" : "", a.data != b.data ? " data" : "", memcmp(a.ne, b.ne, sizeof(a.ne)) ? " ne" : "",
                        memcmp(a.nb, b.nb, sizeof(a.nb)) ? " nb" : "", memcmp(a.op_params, b.op_params, sizeof(a.op_params)) ? " op_params" : "",
                        a.view_offs != b.view_offs || a.view_src != b.view_src ? " view" : a.buffer != b.buffer ? " buffer" : memcmp(a.src, b.src, sizeof(a.src)) ? " src-tensors" : a.flags != b.flags ? " flags" : "", sj,
                        sj >= 0 && cgraph->nodes[i]->src[sj] ? ggml_op_name(cgraph->nodes[i]->src[sj]->op) : "-", sj >= 0 && cgraph->nodes[i]->src[sj] ? cgraph->nodes[i]->src[sj]->name : "-",
                        sj >= 0 ? graph->node_props[i].node_src_data_ptrs[sj] : nullptr, sj >= 0 ? prop.node_src_data_ptrs[sj] : nullptr);
            }
            graph->node_props[i] = prop;
            res = true;
        }
    }

    if (g_cuda_graph_hook_fork) {   // fork: --moe ledger (see g_cuda_graph_hook_fork)
        const ggml_cuda_graph_scratch_fork now = ggml_cuda_scratch_now_fork(cuda_ctx);
        g_cuda_graph_hook_fork(cuda_ctx->device, graph, res ? "cuda-capture" : "cuda-replay", now.base, now.cap);
    }

    return res;
}

// fork: a CUDA graph that does not instantiate names the kernel that broke it. The capture records a launch without checking it against its kernel: a block
// of more threads than the kernel's registers allow fails only here (cudaErrorLaunchOutOfResources), while a shared-memory size over the kernel's limit fails
// at the launch (cudaErrorInvalidValue) and local memory a full card cannot give fails here as cudaErrorMemoryAllocation (micro test 2026-11-17, RTX 3090)
static void ggml_cuda_graph_report_bad_kernels(cudaGraph_t g, cudaError_t err) {
    GGML_LOG_ERROR("%s: the CUDA graph did not instantiate: %s\n", __func__, cudaGetErrorString(err));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12030
    size_t n = 0;
    int bad = 0;
    std::vector<cudaGraphNode_t> nodes;
    if (cudaGraphGetNodes(g, nullptr, &n) == cudaSuccess && n > 0) {
        nodes.resize(n);
        if (cudaGraphGetNodes(g, nodes.data(), &n) != cudaSuccess) {
            nodes.clear();
        }
    }
    // the node CUDA blames: the same graph instantiated once more, asking for it
    cudaGraphInstantiateParams ip = {};
    cudaGraphExec_t x = nullptr;
    const cudaError_t again = cudaGraphInstantiateWithParams(&x, g, &ip);
    if (x != nullptr) {
        (void) cudaGraphExecDestroy(x);
    }
    const ggml_tensor * last = g_cuda_oom_node;
    GGML_LOG_ERROR("%s: instantiated again: %s, result %d, blamed node %p; %zu nodes, the last ggml node captured %s '%s'\n", __func__, cudaGetErrorString(again),
        (int) ip.result_out, (void *) ip.errNode_out, n, last ? ggml_op_desc(last) : "-", last ? last->name : "-");
    for (cudaGraphNode_t nd : nodes) {
        cudaGraphNodeType t = cudaGraphNodeTypeEmpty;
        (void) cudaGraphNodeGetType(nd, &t);
        const char * mark = nd == ip.errNode_out ? " <- BLAMED" : "";
        cudaKernelNodeParams p = {};
        cudaFuncAttributes fa = {};
        if (t != cudaGraphNodeTypeKernel || cudaGraphKernelNodeGetParams(nd, &p) != cudaSuccess || cudaFuncGetAttributes(&fa, p.func) != cudaSuccess) {
            cudaMemcpy3DParms mp = {};
            if (t == cudaGraphNodeTypeMemcpy && cudaGraphMemcpyNodeGetParams(nd, &mp) == cudaSuccess) {
                GGML_LOG_ERROR("%s:   node %p memcpy kind %d, %zu x %zu x %zu B, %p -> %p%s\n", __func__, (void *) nd, (int) mp.kind, mp.extent.width,
                    mp.extent.height, mp.extent.depth, mp.srcPtr.ptr, mp.dstPtr.ptr, mark);
            } else if (n <= 64 || *mark) {
                GGML_LOG_ERROR("%s:   node %p type %d%s\n", __func__, (void *) nd, (int) t, mark);
            }
            (void) cudaGetLastError();
            continue;
        }
        const int threads = (int) (p.blockDim.x * p.blockDim.y * p.blockDim.z);
        const bool over = threads > fa.maxThreadsPerBlock || p.sharedMemBytes > (unsigned) fa.maxDynamicSharedSizeBytes;
        bad += over;
        if (!over && n > 64 && !*mark) {
            continue;
        }
        const char * name = "?";
        (void) cudaFuncGetName(&name, p.func);
        GGML_LOG_ERROR("%s:   node %p kernel %s: grid %ux%ux%u, block %ux%ux%u = %d threads (it allows %d at %d registers), shared memory %u B dynamic "
            "(it allows %d) + %zu static, local %zu B a thread%s%s\n", __func__, (void *) nd, name, p.gridDim.x, p.gridDim.y, p.gridDim.z,
            p.blockDim.x, p.blockDim.y, p.blockDim.z, threads, fa.maxThreadsPerBlock, fa.numRegs, p.sharedMemBytes, fa.maxDynamicSharedSizeBytes,
            fa.sharedSizeBytes, fa.localSizeBytes, over ? " OVER" : "", mark);
    }
    GGML_LOG_ERROR("%s: %d of %zu nodes over their kernel's limits\n", __func__, bad, n);
    (void) cudaGetLastError();
#else
    GGML_UNUSED(g);
#endif
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    // TODO: upper bound once fixed in the CUDA runtime
    if (ggml_cuda_info().runtime_version < 11080 || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

static void ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
        instance.clusters = std::move(clusters);
        return;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        const cudaError_t ie = ggml_cuda_graph_instantiate_fork(&instance.handle, cuda_graph);
        if (ie == cudaErrorMemoryAllocation) {   // fork: see ggml_cuda_oom
            (void) cudaGetLastError();
            instance.handle = nullptr;
            int dev = 0; (void) cudaGetDevice(&dev);
            throw ggml_cuda_oom{dev, 0, "CUDA graph instantiation"};
        }
        if (ie != cudaSuccess) { ggml_cuda_graph_report_bad_kernels(cuda_graph, ie); }
        CUDA_CHECK(ie);
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// fork: nodes of a graph's first chunk: the chunks double from there up to the chunk size, so the card starts after one short launch call and each next
// launch call runs while the card works on the chunk before (chunk-ramp-fork.h). GGML_CUDA_GRAPH_RAMP=0: every chunk the full size (A/B).
static int ggml_cuda_graph_ramp_first(int chunk_size, int n_nodes) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GRAPH_RAMP"); return e == nullptr || atoi(e) != 0; }();
    return on ? ggml_cuda_ramp_first(chunk_size, n_nodes, ggml_cuda_ramp_cost_default()) : chunk_size;
}

// fork: the executables of this context's other cached CUDA graphs are dropped (each warms up and is captured again at its next use): the device
// memory a chunk's instantiation needs once part of its graph ran. An out-of-memory then can no longer give the call back: the layers that ran moved
// their recurrent states on, and the caller cannot take those tokens back ("Compute error": Qwen3.8 Flash Next with its MTP draft, a verify graph's
// chunk at layer 8 with 7 MiB free outside the pool and the room at its most, 2026-11-29). Returns how many executables were dropped.
static size_t ggml_cuda_graph_drop_others_fork(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_graph * keep) {
    size_t n = 0;
    for (auto & kv : cuda_ctx->cuda_graphs) {
        if (kv.second.get() == keep) { continue; }
        for (cudaGraphExec_t inst : kv.second->instances) {
            if (inst != nullptr) { (void) cudaGraphExecDestroy(inst); ++n; }
        }
        kv.second->instances.clear();
        kv.second->warmup_complete = false;
    }
    (void) cudaGetLastError();
    return n;
}

// dev: GGML_CUDA_INST_OOM_TEST=N makes the N-th chunk instantiation that comes after a part of its graph ran fail once with out of memory (the repro
// of ggml_cuda_graph_drop_others_fork's case)
static cudaError_t ggml_cuda_graph_instantiate_chunk_fork(cudaGraphExec_t * x, cudaGraph_t g) {
    static const int test_at = getenv("GGML_CUDA_INST_OOM_TEST") ? atoi(getenv("GGML_CUDA_INST_OOM_TEST")) : 0;
    if (test_at > 0 && g_cuda_chunks_run > 0) {
        static std::atomic<int> test_n{0};
        if (test_n.fetch_add(1) + 1 == test_at) {
            GGML_LOG_WARN("%s: GGML_CUDA_INST_OOM_TEST: chunk instantiation %d after %d chunks of its graph ran fails with out of memory\n", __func__, test_at, (int) g_cuda_chunks_run);
            return cudaErrorMemoryAllocation;
        }
    }
    return ggml_cuda_graph_instantiate_fork(x, g);
}

// end the capture of chunk `idx`, update or create its executable and launch it
static void ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    auto make = [&]() {
        if (idx < graph->instances.size() && graph->instances[idx].handle != nullptr) {
            ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device);
        } else {
            GGML_ASSERT(idx <= graph->instances.size());
            const bool fresh = idx == graph->instances.size();
            if (fresh) { graph->instances.emplace_back(); }
            const cudaError_t ie = ggml_cuda_graph_instantiate_chunk_fork(&graph->instances[idx].handle, cuda_graph);
            if (ie == cudaErrorMemoryAllocation) {   // fork: see ggml_cuda_oom
                (void) cudaGetLastError();
                graph->instances[idx].handle = nullptr;
                if (fresh) { graph->instances.pop_back(); }
                throw ggml_cuda_oom{cuda_ctx->device, 0, "CUDA graph instantiation"};
            }
            if (ie != cudaSuccess) { ggml_cuda_graph_report_bad_kernels(cuda_graph, ie); }
            CUDA_CHECK(ie);
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
            graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
        }
    };
    try {
        try {
            make();
        } catch (const ggml_cuda_oom &) {
            // fork: a part of this graph ran: the others' executables make room, once (ggml_cuda_graph_drop_others_fork); before any part ran the caller
            // takes the call back as before
            const size_t dropped = g_cuda_chunks_run > 0 ? ggml_cuda_graph_drop_others_fork(cuda_ctx, graph) : 0;
            if (dropped == 0) { throw; }
            GGML_LOG_WARN("%s: CUDA%d: chunk %zu of a graph could not be instantiated after %d of its chunks ran: %zu executables of other graphs dropped, "
                    "it is instantiated again\n", __func__, cuda_ctx->device, idx, (int) g_cuda_chunks_run, dropped);
            make();
        }
    } catch (const ggml_cuda_oom &) {
        (void) cudaGraphDestroy(cuda_graph);   // the captured graph is not run: dropped, then the error goes on to ggml_backend_cuda_graph_compute
        throw;
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
    g_cuda_chunks_run++;   // fork: part of this graph has run (ggml_backend_cuda_graph_compute: a later out-of-memory cannot just run it again here)

    // the next chunk is instantiated after the host calls of this one: the runtime does not instantiate a graph while a host function waits
    ggml_cuda_internal_async_serve(*cuda_ctx);
}
#endif // USE_CUDA_GRAPH

















std::vector<int> g_mm_multi_far;   // fork: fusion.cu (the matvec grouping) fills it, the stream note reads it
std::vector<int> g_stream_also_fork;   // fork: gated-add-fork.cu fills it when a launch does an earlier one's work, the stream note reads it


// fork: GGML_CUDA_SCRATCH_CHECK=1 checks the scratch mirrors on real graphs: what each node (or fused group) took from the scratch region, from the region's
// high-water mark around the call, against what ggml_backend_cuda_node_scratch_fork computes for it. A node that took more than computed is a lend that spills
// to the device pool (the DeepSeek 4.1 out-of-memory, 2026-10-27); less is lent blocks experts could hold. Each distinct (op, took, computed) is logged once,
// so a run lists every op that still lacks an exact mirror. Main stream only (the other streams do not take from the region); off: one branch per node.
extern char * g_q8r_buf[GGML_CUDA_MAX_DEVICES];   // the q8 reuse slots of the running graph (below)
static size_t ggml_cuda_scratch_check_begin_fork(int device) {
    ggml_cuda_scratch_region & s = g_cuda_scratch[device];
    const size_t saved = s.hwm;
    s.hwm = s.top;
    return saved;
}
static void ggml_cuda_scratch_check_end_fork(int device, const ggml_cgraph * cgraph, int i0, int n, size_t saved) {
    ggml_cuda_scratch_region & s = g_cuda_scratch[device];
    const size_t took = s.hwm;
    s.hwm = std::max(saved, took);
    if (s.base == nullptr) {   // no region set: nothing was measured
        return;
    }
    static std::atomic<bool> active_shown[GGML_CUDA_MAX_DEVICES];   // once per card: silence after this line means every node took exactly what was computed
    if (!active_shown[device].exchange(true)) {
        GGML_LOG_WARN("scratch check CUDA%d: active (every node's scratch measured against its mirror; mismatches are logged once each)\n", device);
    }
    size_t computed = 0;
    bool has_mm = false;
    for (int k = i0; k < i0 + n; ++k) {
        computed = std::max(computed, ggml_backend_cuda_node_scratch_fork(device, cgraph->nodes[k]));
        has_mm = has_mm || cgraph->nodes[k]->op == GGML_OP_MUL_MAT || cgraph->nodes[k]->op == GGML_OP_MUL_MAT_ID;
    }
    // the q8 reuse slots are taken at the graph's start and sit under every node: a node without a product is computed without them (bug-log 53:
    // every such node read "took 1048576, computed 0" and hid the real mismatches)
    if (!has_mm && g_q8r_buf[device] != nullptr) {
        computed += GGML_PAD(Q8R_BUF_BYTES, 256);
    }
    if (took == computed) {
        return;
    }
    const ggml_tensor * node = cgraph->nodes[i0];
    static std::mutex mtx;
    static std::set<std::tuple<int, std::string, size_t, size_t>> seen;
    std::lock_guard<std::mutex> lock(mtx);
    if (seen.size() < 4096 && seen.insert({ device, ggml_op_desc(node), took, computed }).second) {
        GGML_LOG_WARN("scratch check CUDA%d: %s %s%s [%lld %lld %lld %lld] took %zu bytes, computed %zu (%+lld)\n", device, ggml_op_desc(node), node->name,
                n > 1 ? " (fused group)" : "", (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2], (long long) node->ne[3],
                took, computed, (long long) computed - (long long) took);
    }
}

// fork diagnostics: GGML_CUDA_OP_PROFILE=N times every node on the GPU (an event before each, graphs off, one wait per graph: no idle gaps
// between kernels) and prints the ops by share of GPU time every N graphs, keyed by op, weight type and shape (m x k, columns n);
// a fused group counts as its first node
static const int g_op_prof_every = getenv("GGML_CUDA_OP_PROFILE") ? atoi(getenv("GGML_CUDA_OP_PROFILE")) : 0;
struct ggml_cuda_op_prof {
    std::map<std::string, std::pair<double, int64_t>> t;   // op key -> (us, calls)
    std::vector<cudaEvent_t> ev;
    std::vector<std::string> lab;   // lab[k]: the node that runs between ev[k] and ev[k + 1]
    int graphs = 0;
    void mark(cudaStream_t s, const ggml_tensor * next) {   // starts `next`; nullptr ends the graph
        if (ev.size() <= lab.size()) { cudaEvent_t e; CUDA_CHECK(cudaEventCreate(&e)); ev.push_back(e); }
        CUDA_CHECK(cudaEventRecord(ev[lab.size()], s));
        if (next) {
            char key[160];
            const ggml_tensor * a = next->src[0], * b = next->src[1];
            snprintf(key, sizeof key, "%s %s m=%lld k=%lld n=%lld", ggml_op_desc(next), a ? ggml_type_name(a->type) : "-", a ? (long long) a->ne[1] : 0LL,
                     a ? (long long) a->ne[0] : 0LL, b ? (long long) b->ne[1] : 0LL);
            lab.push_back(key);
            return;
        }
        CUDA_CHECK(cudaEventSynchronize(ev[lab.size()]));
        for (size_t k = 0; k < lab.size(); ++k) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev[k], ev[k + 1]));
            auto & e = t[lab[k]]; e.first += 1e3 * ms; e.second++;
        }
        lab.clear();
        if (++graphs % g_op_prof_every == 0) {
            std::vector<std::pair<double, std::string>> v; double tot = 0.0;
            for (auto & kv : t) { v.push_back({ kv.second.first, kv.first }); tot += kv.second.first; }
            std::sort(v.rbegin(), v.rend());
            GGML_LOG_WARN("op profile: %d graphs, %.1f ms per graph\n", g_op_prof_every, tot / 1e3 / g_op_prof_every);
            for (size_t k = 0; k < v.size() && k < 24; k++) {
                const auto & e = t[v[k].second];
                GGML_LOG_WARN("  %5.1f%%  %8.1f us/graph  %6.1f us/call  %s\n", 100.0 * v[k].first / tot, v[k].first / g_op_prof_every, v[k].first / e.second, v[k].second.c_str());
            }
            t.clear();
        }
    }
};

// fork: GGML_CUDA_Q8_REUSE=1, one quantized copy of a matvec input for all matvecs of the graph that read it (q8reuse-fork.h; mmvq.cu asks here)
static q8_reuse_cache<Q8R_LANES, Q8R_SLOTS> g_q8r[GGML_CUDA_MAX_DEVICES];
char * g_q8r_buf[GGML_CUDA_MAX_DEVICES] = {};

// the slot for this input (nullptr: no reuse, quantize into a buffer of your own); *hit: it holds the quantized input already
void * ggml_cuda_q8_reuse_fork(int device, int lane, const void * src, const int64_t * ne, const int64_t * strides, size_t src_bytes, size_t q8_bytes, bool * hit) {
    *hit = false;
    if (g_q8r_buf[device] == nullptr || q8_bytes > Q8R_SLOT_BYTES || lane < 0 || lane >= Q8R_LANES) {
        return nullptr;
    }
    q8_reuse_key k;
    k.src = src;
    for (int j = 0; j < 4; ++j) { k.ne[j] = ne[j]; }
    for (int j = 0; j < 3; ++j) { k.s[j] = strides[j]; }
    const int slot = g_q8r[device].lookup_or_claim(lane, k, (uintptr_t) src, (uintptr_t) src + src_bytes, *hit);
    static const bool count = getenv("GGML_CUDA_Q8_REUSE_LOG") != nullptr;   // dev: how many quantizes the slots saved; =1 logs one-token lookups only (decode), =2 every lookup
    if (count) {
        static int said = 0;
        if (said < 1200 && (ne[1] == 1 || getenv("GGML_CUDA_Q8_REUSE_LOG")[0] == '2')) { ++said; GGML_LOG_WARN("q8 reuse %s lane %d slot %d src %p ne %lld %lld %lld s %lld %lld %lld\n", *hit ? "HIT " : "miss", lane, slot, src,
                (long long) ne[0], (long long) ne[1], (long long) ne[2], (long long) strides[0], (long long) strides[1], (long long) strides[2]); }
        static uint64_t n_hit = 0, n_all = 0;
        n_hit += *hit; ++n_all;
        if (n_all % 20000 == 0) { GGML_LOG_WARN("q8 reuse: %llu of %llu matvec inputs reused\n", (unsigned long long) n_hit, (unsigned long long) n_all); }
    }
    return g_q8r_buf[device] + ((size_t) lane * Q8R_SLOTS + slot) * Q8R_SLOT_BYTES;
}

// a lane's zeroed counters (n of them) for a kernel that writes a q8_1 copy beside its output; zeroed once a graph, each kernel leaves them zero
static uint32_t g_q8r_cnt_zeroed[GGML_CUDA_MAX_DEVICES] = {};
unsigned * ggml_cuda_q8_cnt_fork(ggml_backend_cuda_context & ctx, size_t n) {
    const int device = ctx.device, lane = ctx.curr_stream_no;
    if (g_q8r_buf[device] == nullptr || n > Q8R_CNT || lane < 0 || lane >= Q8R_LANES) {
        return nullptr;
    }
    unsigned * cnt = (unsigned *) (g_q8r_buf[device] + (size_t) Q8R_LANES * Q8R_SLOTS * Q8R_SLOT_BYTES) + (size_t) lane * Q8R_CNT;
    if (!(g_q8r_cnt_zeroed[device] >> lane & 1u)) {
        CUDA_CHECK(cudaMemsetAsync(cnt, 0, Q8R_CNT * sizeof(unsigned), ctx.stream()));
        g_q8r_cnt_zeroed[device] |= 1u << lane;
    }
    return cnt;
}

void ggml_cuda_q8_written_fork(int device, const ggml_tensor * t) {
    if (g_q8r_buf[device] != nullptr && t->data != nullptr && !ggml_cuda_is_view_or_noop(t)) {   // a view or reshape shares its source's bytes and writes none
        g_q8r[device].written((uintptr_t) t->data, (uintptr_t) t->data + ggml_nbytes(t));
    }
}

// a slot filled by a fused kernel before the graph loop marks the fused nodes written: claimed again after that (ggml_cuda_q8_revive_fork)
ggml_cuda_q8_revive_fork_t g_q8r_revive;

static void ggml_cuda_q8_revive_fork() {
    if (g_q8r_revive.device >= 0) {
        bool hit = false;
        g_q8r[g_q8r_revive.device].lookup_or_claim(g_q8r_revive.lane, g_q8r_revive.k, g_q8r_revive.lo, g_q8r_revive.hi, hit);
        g_q8r_revive.device = -1;
    }
}



static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph_arg, const bool cuda_graph_update_required, const void * graph_key) {
    bool use_cuda_graph = use_cuda_graph_arg;   // fork: false from a chunk whose instantiation ran out of VRAM after earlier chunks ran (below)
    // one profiler per card: its events belong to the card that made them (one shared profiler recorded card 0's events on card 1's stream:
    // "invalid resource handle" in mark, Qwen3.8 8 GB on two cards with GGML_CUDA_OP_PROFILE, 2026-12-11)
    static ggml_cuda_op_prof op_profs[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_op_prof & op_prof = op_profs[cuda_ctx->device];
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    const int         ramp_first = ggml_cuda_graph_ramp_first(chunk_size, cgraph->n_nodes);   // fork: short first chunks
    int               chunk_end  = ggml_cuda_ramp_len(0, ramp_first, chunk_size);
    int               chunk_lo   = 0;   // fork: the first node of the chunk being captured
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    // fork: two streams for a decode graph (ggml-streams-fork.h). A call that goes node by node notes what it launches (rec_new); a capture whose graph was
    // noted before is planned chunk by chunk from that note (sp)
    struct {
        bool   active = false;
        unsigned side_used = 0;      // bit s: side stream s has run something since the last join
        const ggml_cuda_stream_rec_fork * rec = nullptr;
        std::vector<char> skipped;   // per node: run by an earlier launch, the loop never comes to it
        size_t next = 0;             // the next launch of the note
        size_t u0 = 0, u1 = 0;       // the launches of the chunk planned last
        ggml_stream_plan plan;
        int    cur = -1;             // the launch under way, as an index into the plan (-1: none)
    } sp;
    ggml_cuda_stream_rec_fork rec_new;
    const bool rec_on = ggml_cuda_streams_fork() > 0 && !ggml_backend_dry_fork();   // fork: a dry call (the preheat) leaves no stream note behind
    cuda_ctx->curr_stream_no = 0;   // a call that ended in an exception may have left the side stream set
    const auto sp_event = [&](size_t k) -> cudaEvent_t {
        std::vector<cudaEvent_t> & ev = g_cuda_stream_events[cuda_ctx->device];
        while (ev.size() <= k) {
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            ev.push_back(e);
        }
        return ev[k];
    };
    // the side stream's work ends before the main stream goes on: at a chunk's end (its capture may end only then) and at the graph's
    const auto sp_join = [&] {
        for (int st = 1; st < GGML_STREAMS_MAX; ++st) {
            if (sp.side_used & (1u << st)) {
                CUDA_CHECK(cudaEventRecord(sp_event((size_t) st), cuda_ctx->stream(cuda_ctx->device, st)));
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(cuda_ctx->device, 0), sp_event((size_t) st)));
            }
        }
        if (sp.side_used) { ggml_cuda_scratch_side_join_fork(cuda_ctx->device); }
        sp.side_used = 0;
        cuda_ctx->curr_stream_no = 0;
        sp.cur = -1;
    };
    // a chunk starts at node i_from and ends before the first node at or behind node_end that the loop comes to: its launches are planned
    const auto sp_chunk = [&](int i_from, int node_end) {
        int cut = cgraph->n_nodes;
        for (int j = std::max(i_from, node_end); node_end > 0 && j < cgraph->n_nodes; ++j) {
            if (!sp.skipped[j]) { cut = j; break; }
        }
        sp.u0 = sp.next;
        sp.u1 = sp.u0;
        std::vector<ggml_stream_unit> units;
        while (sp.u1 < sp.rec->leader.size() && sp.rec->leader[sp.u1] < cut) {
            units.push_back(ggml_cuda_stream_unit_fork(cgraph, sp.rec->leader[sp.u1], sp.rec->members[sp.u1], sp.rec->also[sp.u1]));
            sp.u1++;
        }
        const std::vector<uint8_t> no_cut(units.size(), 0);
        // what a wait across the streams costs, in microseconds (GGML_CUDA_STREAMS_SWITCH_US): a launch moves only when it starts earlier by more than that
        static const float switch_us = [] { const char * e = getenv("GGML_CUDA_STREAMS_SWITCH_US"); return e ? (float) atof(e) : 1.0f; }();
        sp.plan = ggml_stream_plan_pick(units, no_cut, switch_us, ggml_cuda_streams_fork());   // the fewest streams with the best estimate, up to the set count
        static const bool check = getenv("GGML_CUDA_STREAMS_CHECK") != nullptr;
        if (check && !ggml_stream_plan_check(units, no_cut, sp.plan)) {
            GGML_ABORT("CUDA%d streams: the plan of the chunk at node %d lets two launches that share memory run out of order", cuda_ctx->device, i_from);
        }
        static std::atomic<int> said{0};
        if (said.fetch_add(1) < 12) {
            int n_wait = 0;
            for (const ggml_stream_ids & w : sp.plan.wait) { for (int x : w) { n_wait += x >= 0; } }
            GGML_LOG_WARN("CUDA%d streams: chunk of %zu launches from node %d: %d beside the main chain on %d streams, %d waits, estimated %.0f -> %.0f us\n", cuda_ctx->device,
                    units.size(), i_from, sp.plan.n_side, sp.plan.n_streams - 1, n_wait, sp.plan.t_serial, sp.plan.t_plan);
        }
        // GGML_CUDA_STREAMS_DEBUG=1: the plan of each card's first chunks, launch by launch (which launch each one waits for, and what keeps it on the main chain)
        // =NAME: of the first two chunks that hold the node NAME, with each launch's memory, and the nodes no launch was noted for
        static const char * dump = getenv("GGML_CUDA_STREAMS_DEBUG");
        static std::atomic<int> dumped{0};
        const bool named = dump && !isdigit((unsigned char) dump[0]);
        bool here = dump != nullptr;
        for (int j = i_from; named && j <= cut; ++j) { here = j < cut && strcmp(cgraph->nodes[j]->name, dump) == 0; if (here) { break; } }
        if (here && dumped.fetch_add(1) < (named ? 2 : 4)) {
            std::vector<char> noted(cgraph->n_nodes, 0);
            for (size_t k = sp.u0; named && k < sp.u1; ++k) {
                for (int m : sp.rec->members[k]) { noted[m] = 1; }
                std::string mem;
                for (int m : sp.rec->members[k]) { mem += " " + std::string(cgraph->nodes[m]->name) + ":" + ggml_op_name(cgraph->nodes[m]->op); }
                char b[64];
                for (const auto & r : units[k - sp.u0].reads)  { snprintf(b, sizeof(b), " r %zx-%zx", (size_t) r.lo, (size_t) r.hi); mem += b; }
                for (const auto & r : units[k - sp.u0].writes) { snprintf(b, sizeof(b), " w %zx-%zx", (size_t) r.lo, (size_t) r.hi); mem += b; }
                GGML_LOG_WARN("CUDA%d streams: launch %zu:%s\n", cuda_ctx->device, k - sp.u0, mem.c_str());
            }
            for (int j = i_from; named && j < cut; ++j) {
                if (!noted[j] && !ggml_cuda_is_view_or_noop(cgraph->nodes[j])) { GGML_LOG_WARN("CUDA%d streams: node %d %s (%s) is in no launch's note\n", cuda_ctx->device, j, cgraph->nodes[j]->name, ggml_op_name(cgraph->nodes[j]->op)); }
            }
            for (size_t k = 0; k < units.size(); ++k) {
                const ggml_tensor * t = cgraph->nodes[units[k].leader];
                int dep = -1;   // the latest earlier launch it shares memory with
                for (int v = (int) k - 1; v >= 0 && dep < 0; --v) {
                    if (ggml_stream_conflict(units[v], units[k])) { dep = v; }
                }
                std::string waits;
                for (int x : sp.plan.wait[k]) { if (x >= 0) { waits += (waits.empty() ? ", waits for " : " ") + std::to_string(x); } }
                const char * where[GGML_STREAMS_MAX] = { "main", "SIDE1", "SIDE2", "SIDE3", "SIDE4", "SIDE5", "SIDE6", "SIDE7" };
                GGML_LOG_WARN("CUDA%d streams: %3zu %-5s %-14s %-28s %6.1f us%s%s  after %d (%s)%s\n", cuda_ctx->device, k, where[sp.plan.stream[k]], ggml_op_name(t->op), t->name,
                        units[k].cost, units[k].movable ? "" : " fixed", units[k].fills ? " fills" : "", dep, dep >= 0 ? cgraph->nodes[units[dep].leader]->name : "-", waits.c_str());
            }
        }
        CUDA_CHECK(cudaEventRecord(sp_event(0), cuda_ctx->stream(cuda_ctx->device, 0)));   // what the side stream starts behind in this chunk
    };
    // before a launch at node i: its stream, and the launch of the other stream it has to follow
    const auto sp_before = [&](int i) {
        if (!sp.active) {
            return;
        }
        if (sp.next >= sp.u1 || sp.rec->leader[sp.next] != i) {   // not the launches the plan was made from: one stream from here on
            sp_join();
            sp.active = false;
            return;
        }
        sp.cur = (int) (sp.next++ - sp.u0);
        const int st = sp.plan.stream[sp.cur];
        if (st >= 1 && !(sp.side_used & (1u << st))) {
            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(cuda_ctx->device, st), sp_event(0)));
            sp.side_used |= 1u << st;
        }
        for (int w : sp.plan.wait[sp.cur]) {
            if (w >= 0) { CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(cuda_ctx->device, st), sp_event(GGML_STREAMS_MAX + (size_t) w))); }
        }
        cuda_ctx->curr_stream_no = st;
    };
    // behind a launch: the event a later launch of the other stream waits for, and the note of what ran (the nodes a fusion marked further on, too)
    // every node a launch ran: its own, those behind it that it skips, and all it marked as done, however far on. A window of 16 nodes missed the state's copy of a conv step
    // whose nodes lay further apart (Kimi K3.1 with parts of its graph elsewhere): another launch then ran beside the store
    const auto launch_members = [&](int i, int n_skip, const std::vector<bool> & fused, const std::vector<bool> & fused_was) {
        std::vector<int> m;
        for (int k = 0; k <= n_skip; ++k) { m.push_back(i + k); }
        if (fused != fused_was) {
            for (int j = 0; j < cgraph->n_nodes; ++j) {
                if (fused[j] && !fused_was[j] && (j < i || j > i + n_skip)) { m.push_back(j); }
            }
        }
        for (int f : g_mm_multi_far) {   // the matvec grouping's members, however far ahead
            if (std::find(m.begin(), m.end(), f) == m.end()) { m.push_back(f); }
        }
        return m;
    };
    const auto sp_after = [&](int i, int n_skip, const std::vector<bool> & fused, const std::vector<bool> & fused_was) {
        struct far_clear { ~far_clear() { g_mm_multi_far.clear(); g_stream_also_fork.clear(); } } far_c;
        if (sp.cur >= 0) {
            // the plan knows the memory of the nodes that were noted: a launch of other nodes under the same first node is one it was not made for
            const std::vector<int> ran = launch_members(i, n_skip, fused, fused_was), & noted = sp.rec->members[sp.u0 + sp.cur];
            if (ran != noted || g_stream_also_fork != sp.rec->also[sp.u0 + sp.cur]) {
                GGML_LOG_ERROR("launch memory: CUDA%d %s (%s) ran %zu nodes, %zu were noted for the stream plan and does not say so\n", cuda_ctx->device, cgraph->nodes[i]->name, ggml_op_name(cgraph->nodes[i]->op), ran.size(), noted.size());
                static const bool strict = getenv("LLAMA_STRICT_FORK") && atoi(getenv("LLAMA_STRICT_FORK")) != 0;
                if (strict) { GGML_ABORT("launch memory: a launch of other nodes than the stream plan was made for"); }
            }
            if (sp.plan.record[sp.cur]) {
                CUDA_CHECK(cudaEventRecord(sp_event(GGML_STREAMS_MAX + (size_t) sp.cur), cuda_ctx->stream()));
            }
            cuda_ctx->curr_stream_no = 0;
            sp.cur = -1;
        }
        if (rec_on) {
            rec_new.leader.push_back(i);
            rec_new.members.push_back(launch_members(i, n_skip, fused, fused_was));
            rec_new.also.push_back(g_stream_also_fork);
        }
    };

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            std::vector<bool> nodes_fused(cgraph->n_nodes, false);
            // fork, --moe fuse-off=GLU+MUL: the fusions that start at these ops stay apart, to name the one a bug needs or to time it (GGML_CUDA_DISABLE_FUSION parts all of them
            // and changes the allocation too). Read for each graph: the first one is computed before the options are read
            const char * fuse_off_env = getenv("GGML_CUDA_FUSE_OFF");
            const std::string fuse_off = fuse_off_env ? "+" + std::string(fuse_off_env) + "+" : std::string();
#ifdef USE_CUDA_GRAPH
            if (rec_on && use_cuda_graph && cuda_graph_update_required && stream_ctx.concurrent_events.empty() && cgraph->n_nodes >= 32) {
                // a decode graph: a prompt pass's kernels fill the card one at a time, nothing to gain beside them. A node that writes into another tensor
                // (a row of the KV, a state) has that tensor's size and says nothing
                const char * why = nullptr, * big = nullptr;
                if (!ggml_stream_graph_may_split(ggml_cuda_stream_node_max_fork(cgraph->nodes, cgraph->n_nodes, &big))) { why = big; }
                std::lock_guard<std::mutex> lock(g_cuda_stream_rec_mtx);
                const auto it = g_cuda_stream_recs.find({ cuda_ctx->device, graph_key });
                static std::atomic<int> said{0};
                if ((why || it == g_cuda_stream_recs.end() || it->second.n_nodes != cgraph->n_nodes) && said.fetch_add(1) < 6) {
                    GGML_LOG_WARN("CUDA%d streams: a graph of %d nodes stays on one stream: %s%s\n", cuda_ctx->device, cgraph->n_nodes,
                            why ? "a node of over 4 MiB, " : it == g_cuda_stream_recs.end() ? "no call of it noted yet" : "its last call had another node count", why ? why : "");
                }
                if (!why && it != g_cuda_stream_recs.end() && it->second.n_nodes == cgraph->n_nodes) {
                    sp.rec    = &it->second;
                    sp.active = true;
                    sp.skipped.assign(cgraph->n_nodes, 0);
                    for (size_t u = 0; u < sp.rec->leader.size(); ++u) {
                        for (int m : sp.rec->members[u]) {
                            if (m != sp.rec->leader[u] && m >= 0 && m < cgraph->n_nodes) { sp.skipped[m] = 1; }
                        }
                    }
                    sp_chunk(0, chunk_end);
                }
            }
#endif // USE_CUDA_GRAPH
            // fork: q8 reuse slots live for this graph only (the pool hands out the same bytes on every capture, so a captured graph replays them)
            ggml_cuda_pool_alloc<char> q8r_alloc(cuda_ctx->pool());
            struct q8r_guard { int d; ~q8r_guard() { g_q8r_buf[d] = nullptr; } } q8r_g { cuda_ctx->device };
            bool q8r_mm = false;
            for (int k = 0; k < cgraph->n_nodes && !q8r_mm; ++k) { q8r_mm = cgraph->nodes[k]->op == GGML_OP_MUL_MAT || cgraph->nodes[k]->op == GGML_OP_MUL_MAT_ID; }
            if (q8r_mm && ggml_cuda_q8_reuse_on()) {   // the same test as the scratch mirror (ggml_backend_cuda_nodes_scratch_fork), so the region holds it
                g_q8r_buf[cuda_ctx->device] = q8r_alloc.alloc(Q8R_BUF_BYTES);
                g_q8r[cuda_ctx->device].reset();
                g_q8r_cnt_zeroed[cuda_ctx->device] = 0;
            }
            const bool fuse_why_on = ggml_cuda_fuse_why_fork::wanted(cuda_ctx->device, cgraph);   // fork, dev (fuse-why-fork.h): a new graph size only
            ggml_cuda_fuse_why_fork fuse_why;
            std::unique_ptr<ggml_cuda_fuse_miss_fork> fuse_miss(!ggml_cuda_fusion_disabled() && fuse_off.empty() && ggml_cuda_fuse_miss_fork::claim(cuda_ctx->device, cgraph) ? new ggml_cuda_fuse_miss_fork(cgraph) : nullptr);
            if (fuse_miss) { fuse_miss->no_kernel = ggml_cuda_fuse_no_kernel_fork; }
            // fork: every launch of this call between two events (chain-share-fork.h)
            struct chain_clock { std::vector<ggml_cuda_chain_launch_fork> launches; std::vector<cudaEvent_t> ev; ~chain_clock() { for (cudaEvent_t e : ev) { (void) cudaEventDestroy(e); } } };
            // the caller may hold a capture open (ggml_backend_cuda_comm_graphs_between_fork records both cards node by node): no clock and no look at memory in there
            cudaStreamCaptureStatus open_capture = cudaStreamCaptureStatusNone;
            const bool looks = !use_cuda_graph && cudaStreamIsCapturing(cuda_ctx->stream(), &open_capture) == cudaSuccess && open_capture == cudaStreamCaptureStatusNone;
            std::unique_ptr<chain_clock> chain(ggml_cuda_chain_share_fork::limit() > 0 && looks && !ggml_cuda_fusion_disabled() && fuse_off.empty() &&
                    ggml_cuda_chain_book_fork::get().due(cuda_ctx->device, cgraph) ? new chain_clock : nullptr);
            const auto chain_event = [&] {
                if (!chain) { return; }
                chain->ev.emplace_back();
                CUDA_CHECK(cudaEventCreate(&chain->ev.back()));
                CUDA_CHECK(cudaEventRecord(chain->ev.back(), cuda_ctx->stream()));
            };
            const auto chain_launch = [&](int i, bool alone, std::vector<int> nodes) { if (chain) { chain_event(); chain->launches.push_back({ i, alone, 0, std::move(nodes) }); } };
            std::unique_ptr<ggml_cuda_touch_check_fork> touch(ggml_cuda_touch_check_fork::on() && looks ?
                    new ggml_cuda_touch_check_fork(cgraph, cuda_ctx->stream(), ggml_backend_cuda_buffer_type(cuda_ctx->device)) : nullptr);
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                g_cuda_oom_node = node;
                ggml_cuda_q8_written_fork(cuda_ctx->device, node);   // before it runs: a quantized copy of memory this node writes is stale   // fork: the op an out-of-memory came from (ggml_cuda_oom_report)
                if (nodes_fused[i]) {
                    continue;
                }
                if (g_op_prof_every > 0 && !use_cuda_graph && !ggml_is_empty(node) && node->op != GGML_OP_NONE) { op_prof.mark(cuda_ctx->stream(), node); }
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active && !ggml_cuda_internal_async_open(*cuda_ctx)) {
                    sp_join();
                    bool launched = true;
                    try {
                        ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);
                    } catch (const ggml_cuda_oom & e) {
                        // fork: earlier chunks of this graph ran, this chunk's kernels were captured and never launched: they and the rest run now without a
                        // CUDA graph (nothing runs twice), instead of failing the request (Qwen3.8 + MTP, 70 chunks: "Compute error", 2026-11-29). Before any chunk
                        // ran the caller handles it as before (ggml_backend_cuda_graph_compute runs the whole graph without one)
                        if (g_cuda_chunks_run == 0 || e.bytes != 0) { throw; }
                        launched = false;
                    }
                    if (launched) {
                        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                        chunk_end = i + ggml_cuda_ramp_len((int) n_chunks, ramp_first, chunk_size);   // fork: the ramp doubles up to chunk_size
                        chunk_lo  = i;
                        if (sp.active) { sp_chunk(i, chunk_end); }
                    } else {
                        GGML_LOG_WARN("%s: CUDA%d: chunk %zu (nodes %d..%d) could not be instantiated after %d chunks of its graph ran: it and the rest of the graph "
                                "run without a CUDA graph; the graph is captured again at its next call\n", __func__, cuda_ctx->device, n_chunks - 1, chunk_lo, i - 1,
                                (int) g_cuda_chunks_run);
                        for (cudaGraphExec_t inst : graph->instances) { if (inst != nullptr) { (void) cudaGraphExecDestroy(inst); } }
                        graph->instances.clear();   // the next call captures it whole (an empty list means update required)
                        (void) cudaGetLastError();
                        use_cuda_graph = false;
                        sp.active = false;
                        g_q8r[cuda_ctx->device].reset();   // the captured chunk's quantized copies were never written
                        std::fill(nodes_fused.begin() + chunk_lo, nodes_fused.end(), false);
                        prev_i = chunk_lo - 1;
                        i = chunk_lo - 1;   // the loop's ++i: the chunk's first node
                        continue;
                    }
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                static const bool scratch_check = getenv("GGML_CUDA_SCRATCH_CHECK") != nullptr;   // fork: ggml_cuda_scratch_check_end_fork
                // only the context the region is lent to takes from it: another context's nodes (a draft between two target steps) would read as "took 0"
                const bool check_node = scratch_check && cuda_ctx->curr_stream_no == 0
                    && (g_cuda_scratch[cuda_ctx->device].owner == nullptr || g_cuda_scratch[cuda_ctx->device].owner == cuda_ctx);
                const size_t check_saved = check_node ? ggml_cuda_scratch_check_begin_fork(cuda_ctx->device) : 0;
                ggml_cuda_internal_async_join(*cuda_ctx, node);


                if (node->op == GGML_OP_MUL_MAT_ID && g_obs_full_on.load(std::memory_order_relaxed)) {
                    ggml_cuda_obs_full_count(*cuda_ctx, node, node->src[2]);   // fork: --moe uniqdump (every router pick, fused or not)
                }
                const std::vector<bool> fused_was = nodes_fused;
                sp_before(i);
                const bool fuse_no = ggml_cuda_fusion_disabled() || (!fuse_off.empty() && fuse_off.find("+" + std::string(ggml_op_name(node->op)) + "+") != std::string::npos);
                if (touch) { touch->save(touch->before); }
                chain_event();
                int nodes_to_skip = fuse_no ? 0 : ggml_cuda_try_fuse_fork(cuda_ctx, cgraph, i, nodes_fused);
                const auto touch_check = [&](int n_skip) {
                    if (!touch) { return; }
                    const std::vector<int> grouped = g_mm_multi_far, also = g_stream_also_fork;
                    std::vector<int> m = launch_members(i, n_skip, nodes_fused, fused_was);
                    static const bool forget = atoi(getenv("GGML_CUDA_TOUCH_CHECK")) == 2;   // the test of the test: notes that hold only the first node must be found
                    if (forget) { m.resize(1); }
                    touch->check(ggml_cuda_stream_unit_fork(cgraph, i, m, also), m, [&] {
                        std::vector<bool> f = fused_was;
                        g_mm_multi_far.clear();
                        if (!also.empty()) { ggml_cuda_gated_add_again_fork(); }   // it computes a sum that an earlier launch left to it
                        if ((fuse_no ? 0 : ggml_cuda_try_fuse_fork(cuda_ctx, cgraph, i, f)) == 0 && !f[i]) { ggml_cuda_compute_forward(*cuda_ctx, cgraph->nodes[i]); }
                    });
                    g_mm_multi_far = grouped;
                    g_stream_also_fork = also;
                };

                if (nodes_fused[i]) {
                    // the node was handled by a fusion together with a future consumer
                    if (fuse_why_on) { ++fuse_why.fused[std::string(ggml_op_desc(node)) + " (with a later consumer) " + ggml_cuda_fuse_why_fork::shape(node)]; }
                    chain_launch(i, false, launch_members(i, 0, nodes_fused, fused_was));
                    touch_check(0);
                    sp_after(i, 0, nodes_fused, fused_was);
                    continue;
                }
                // only the first node of a fused group can join
                for (int j = i + 1; j <= i + nodes_to_skip; ++j) {
                    GGML_ASSERT(!ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j]));
                }

                if (nodes_to_skip != 0) {
                    if (fuse_why_on) { fuse_why.group(cgraph, i, std::min(i + nodes_to_skip, cgraph->n_nodes - 1)); }
                    for (int k = 1; k <= nodes_to_skip && i + k < cgraph->n_nodes; ++k) { ggml_cuda_q8_written_fork(cuda_ctx->device, cgraph->nodes[i + k]); }
                    ggml_cuda_q8_revive_fork();   // a slot the fused kernel filled stays valid
                    chain_launch(i, false, launch_members(i, nodes_to_skip, nodes_fused, fused_was));
                    touch_check(nodes_to_skip);
                    sp_after(i, nodes_to_skip, nodes_fused, fused_was);
                    if (check_node) { ggml_cuda_scratch_check_end_fork(cuda_ctx->device, cgraph, i, nodes_to_skip + 1, check_saved); }
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                // fork diagnostics: GGML_NVTX=2 puts an NVTX range around every node, so Nsight Systems shows which op holds the host thread inside a launch
                static const bool nvtx_nodes = getenv("GGML_NVTX") && atoi(getenv("GGML_NVTX")) == 2;
                if (nvtx_nodes) { char nb[128]; snprintf(nb, sizeof nb, "NODE %s %s", ggml_op_desc(node), node->name); nvtxRangePushA(nb); }
                if (fuse_why_on) { fuse_why.lone(cgraph, i); }
                if (fuse_miss) { fuse_miss->ran_alone(i); }
                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (nvtx_nodes) { nvtxRangePop(); }
                if (check_node) { ggml_cuda_scratch_check_end_fork(cuda_ctx->device, cgraph, (int) i, 1, check_saved); }
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
                chain_launch(i, nodes_fused == fused_was && g_mm_multi_far.empty(), launch_members(i, 0, nodes_fused, fused_was));
                touch_check(0);
                sp_after(i, 0, nodes_fused, fused_was);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            sp_join();
            if (fuse_miss) {   // fork: kernels that were not used say so; in a run of ours (LLAMA_STRICT_FORK=1) the program ends here
                const std::vector<std::string> lines = fuse_miss->lines(cuda_ctx->device);
                for (const std::string & l : lines) { GGML_LOG_ERROR("%s\n", l.c_str()); }
                for (const std::string & l : fuse_miss->lines_sized(cuda_ctx->device)) {
                    if (l.rfind("MISSED SPEEDUP", 0) == 0) { GGML_LOG_WARN("%s\n", l.c_str()); } else { GGML_LOG_INFO("%s\n", l.c_str()); }
                }
                static const bool strict = getenv("LLAMA_STRICT_FORK") && atoi(getenv("LLAMA_STRICT_FORK")) != 0;
                if (strict && !lines.empty()) { GGML_ABORT("%s", lines[0].c_str()); }
            }
            if (chain) {
                for (int st = 0; st < GGML_CUDA_MAX_STREAMS; ++st) { if (cuda_ctx->streams[cuda_ctx->device][st]) { CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->streams[cuda_ctx->device][st])); } }
                GGML_ASSERT(chain->ev.size() == 2 * chain->launches.size());
                for (size_t k = 0; k < chain->launches.size(); ++k) {
                    float ms = 0;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, chain->ev[2*k], chain->ev[2*k + 1]));
                    chain->launches[k].us = 1e3 * ms;
                }
                ggml_cuda_chain_book_fork::get().timed(cuda_ctx->device, cgraph, ggml_cuda_chain_share_fork(cgraph, chain->launches, ggml_cuda_fuse_no_kernel_fork),
                    ggml_cuda_chain_table_fork(cgraph, chain->launches));
            }
            if (fuse_why_on) {   // once per graph size on a device (a graph of the same size is the same graph: the first 24 sizes)
                if (ggml_cuda_fuse_why_fork::claim(cuda_ctx->device, cgraph)) {
                    GGML_LOG_WARN("fuse why: device %d graph of %d nodes\n", cuda_ctx->device, cgraph->n_nodes);
                    for (const std::string & l : fuse_why.report(40)) { GGML_LOG_WARN("fuse why: %s\n", l.c_str()); }
                }
            }
            if (rec_on) {
                rec_new.n_nodes = cgraph->n_nodes;
                std::vector<char> works(cgraph->n_nodes);
                for (int j = 0; j < cgraph->n_nodes; ++j) { works[j] = !ggml_cuda_is_view_or_noop(cgraph->nodes[j]) && (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE); }
                // a node that no launch names was run by one that does not say so: the plan cannot know its memory, and the graph runs on one stream
                const int lost = ggml_stream_first_unnoted(rec_new.members, works);
                std::lock_guard<std::mutex> lock(g_cuda_stream_rec_mtx);
                if (lost < 0) {
                    g_cuda_stream_recs[{ cuda_ctx->device, graph_key }] = std::move(rec_new);
                } else {
                    g_cuda_stream_recs.erase({ cuda_ctx->device, graph_key });
                    GGML_LOG_ERROR("launch memory: CUDA%d %s (%s) ran in a launch that does not name it: the graph runs on one stream\n", cuda_ctx->device, cgraph->nodes[lost]->name, ggml_op_name(cgraph->nodes[lost]->op));
                    static const bool strict = getenv("LLAMA_STRICT_FORK") && atoi(getenv("LLAMA_STRICT_FORK")) != 0;
                    if (strict) { GGML_ABORT("launch memory: a launch ran a node that it does not name"); }
                }
                sp.rec = nullptr;
            }
            if (g_op_prof_every > 0 && !use_cuda_graph) { op_prof.mark(cuda_ctx->stream(), nullptr); }

            ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
        }

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA || g_op_prof_every > 0) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// graphs whose CUDA graph could not be instantiated for lack of VRAM: run without one from then on (keyed like the CUDA graphs, by the graph's first node)
static std::mutex                      g_cuda_graph_oom_mtx;
static std::unordered_set<const void *> g_cuda_graph_oom_keys;
static std::unordered_map<const void *, int> g_cuda_graph_oom_tries;   // failed instantiations of a graph before any of it ran (ggml_cuda_oom_reset)
static bool ggml_cuda_graph_oom_disabled(const void * key) {
    std::lock_guard<std::mutex> lk(g_cuda_graph_oom_mtx);
    return g_cuda_graph_oom_keys.count(key) != 0;
}

// fork: the catch of a CUDA out-of-memory (ggml_cuda_oom): leaves the context as if the graph had not been run
static void ggml_cuda_oom_reset(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_oom & e, bool capture_counted, const void * graph_key) {
    const int dev = cuda_ctx->device;
    ggml_cuda_set_device(dev);
    // an op threw in the middle of a capture: end every open capture on this context's streams and drop what was captured
    for (int i = 0; i < GGML_CUDA_MAX_STREAMS; ++i) {
        cudaStream_t st = cuda_ctx->streams[dev][i];
        if (st == nullptr) { continue; }
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            cudaGraph_t g = nullptr;
            (void) cudaStreamEndCapture(st, &g);
            if (g != nullptr) { (void) cudaGraphDestroy(g); }
        }
    }
    (void) cudaGetLastError();
    cuda_ctx->curr_stream_no = 0;
    // what was launched before the failure finishes first (its pool memory is given back as the exception unwinds, the next call may reuse it)
    for (int i = 0; i < GGML_CUDA_MAX_STREAMS; ++i) {
        if (cuda_ctx->streams[dev][i] != nullptr) { (void) cudaStreamSynchronize(cuda_ctx->streams[dev][i]); }
    }
    (void) cudaGetLastError();
#ifdef USE_CUDA_GRAPH
    if (capture_counted) {   // the capture's hold on the lock other contexts wait on (taken in ggml_backend_cuda_graph_compute, given back after the last chunk)
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }
    // only this graph's CUDA graph could not be instantiated, before any of it ran: CUDA's room at the pool's tail grows for it (llama_context::decode) and it
    // is captured again at its next call; the other graphs keep theirs (dropping them freed nothing the room does not give, and each failed in turn one call
    // later: GLM 3.0 room_tag_fix 2026-11-16, all 42 decode graphs of the two cards)
    const bool inst_only = e.bytes == 0 && e.fit >= 0 && g_cuda_chunks_run == 0;
    // the executables of every cached CUDA graph hold device memory: dropped, each graph warms up and is captured again when it is next used
    for (auto & kv : cuda_ctx->cuda_graphs) {
        if (inst_only && kv.first != graph_key) { continue; }   // its own go (a failed re-instantiation leaves a null entry), warmed up again
        for (cudaGraphExec_t inst : kv.second->instances) {
            if (inst != nullptr) { (void) cudaGraphExecDestroy(inst); }
        }
        kv.second->instances.clear();
        kv.second->warmup_complete = false;
    }
    if (e.bytes == 0 && e.fit >= 0) {   // the CUDA graph of this graph could not be instantiated: this graph runs without one
        std::lock_guard<std::mutex> lk(g_cuda_graph_oom_mtx);
        // from then on: after a part of the graph ran (the caller runs it again, it must not fail the same way) or at its third failure (the room at its most)
        if (!inst_only || ++g_cuda_graph_oom_tries[graph_key] >= 3) { g_cuda_graph_oom_keys.insert(graph_key); }
    }
#else
    GGML_UNUSED(e);
    GGML_UNUSED(capture_counted);
    GGML_UNUSED(graph_key);
#endif
    (void) cudaGetLastError();
}

// the error goes to the caller: llama_context::decode takes the call back and runs it again (smaller after a pool out-of-memory)
static enum ggml_status ggml_cuda_oom_report(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_oom & e) {
    g_cuda_last_oom = e;
    g_cuda_oom_count.fetch_add(1);
    // the op that asked (its result's shape and its first two inputs'): what a prediction of the pass's temporaries has to cover
    char at[256] = "";
    if (const ggml_tensor * t = g_cuda_oom_node) {
        auto sh = [](const ggml_tensor * x) { return x ? std::to_string(x->ne[0]) + "x" + std::to_string(x->ne[1]) + "x" + std::to_string(x->ne[2]) + "x" + std::to_string(x->ne[3]) + " " + ggml_type_name(x->type) : std::string("-"); };
        snprintf(at, sizeof at, " at %s '%s' %s <- %s, %s", ggml_op_desc(t), t->name, sh(t).c_str(), sh(t->src[0]).c_str(), sh(t->src[1]).c_str());
    }
    GGML_LOG_WARN("%s: CUDA out of memory on device %d (%s%s)%s: the graph was not run, the caller runs it again\n", __func__, cuda_ctx->device, e.where,
                  e.bytes ? (", " + std::to_string(e.bytes >> 20) + " MiB more asked for").c_str() : "", at);
    return GGML_STATUS_ALLOC_FAILED;
}

// for libllama: the number of out-of-memory errors caught so far and the last one's device and size (ggml_backend_reg_get_proc_address)
static int ggml_backend_cuda_last_oom_fork(int * device, size_t * bytes, double * fit) {
    if (device) { *device = g_cuda_last_oom.device; }
    if (bytes)  { *bytes  = g_cuda_last_oom.bytes; }
    if (fit)    { *fit    = g_cuda_last_oom.fit; }
    return g_cuda_oom_count.load();
}

// fork (2026-11-17, pc-qni4: Qwen3.8 IQ4_XS, a 15543-token pass after one of 13782): a kernel CUDA loads on its first use (lazy loading) on a card without room
// for its code stays broken for the rest of the process. The load fails with out of memory, and every later launch fails however much VRAM comes back: "too many
// resources requested for launch" at the CUDA graph's instantiation, "unknown error" launched directly (micro test, RTX 3090, CUDA 13.2). The room libllama gives
// CUDA after that out-of-memory cannot help the call. A kernel loads only in a graph that is not a replay of a CUDA graph (its first run, which runs directly,
// or its capture), so before such a graph a card with the fork's room must have room for a kernel's code: else the out-of-memory comes now, before any of the
// graph runs or loads, and libllama grows CUDA's room and runs the call again (fit = -1, CUDA's own memory). libllama keeps 64 MiB free after a give-back, so
// this rarely trips. After 4 trips in a row without room (the room at its most) the graph runs as before.
extern "C" int ggml_backend_sched_gpu_ran_fork(void);   // ggml-backend.cpp: the non-CPU splits of the running compute that were issued
static constexpr size_t GGML_CUDA_LOAD_ROOM_FORK = (size_t) 16 << 20;
static void ggml_cuda_kernel_load_guard_fork(int device, const ggml_cgraph * cgraph) {
    if (!g_cuda_room_on_fork[device].load(std::memory_order_relaxed)) {
        return;
    }
    // dev: GGML_CUDA_LOAD_GUARD_TEST=N trips the guard once, at the N-th graph with a decode bell it sees, whatever is free: the repro of a call that is
    // taken back before any of it ran while the scheduler's bell thread already waits for its layers
    static const int test_at = getenv("GGML_CUDA_LOAD_GUARD_TEST") ? atoi(getenv("GGML_CUDA_LOAD_GUARD_TEST")) : 0;
    if (test_at > 0) {
        static std::atomic<int> test_n{0};
        bool bell = false;
        for (int i = 0; i < cgraph->n_nodes && !bell; ++i) { bell = cgraph->nodes[i]->op == GGML_OP_MOE_BELL; }
        if (bell && test_n.fetch_add(1) + 1 == test_at) {
            GGML_LOG_WARN("%s: GGML_CUDA_LOAD_GUARD_TEST: CUDA%d: the guard trips at bell graph %d (%d nodes)\n", __func__, device, test_at, cgraph->n_nodes);
            throw ggml_cuda_oom{device, 0, "room for a kernel loaded on its first use", -2.0};
        }
    }
    // the call's first split checks every card with a room: a card short of it later in the call ran out after the earlier cards had run their layers, so
    // the call could not be taken back as never run, and a recurrent layer's state and replay rows were left half advanced (NemoChonk Flash + MTP on two
    // cards, 2026-12-21: CUDA1 out of memory loading a kernel in a 2-token pass after CUDA0 ran, NaN logits 30 tokens later)
    if (ggml_backend_sched_gpu_ran_fork() == 0) {
        for (int d = 0; d < ggml_cuda_info().device_count; ++d) {
            if (d == device || !g_cuda_room_on_fork[d].load(std::memory_order_relaxed)) { continue; }
            ggml_cuda_set_device(d);
            size_t fd = 0, td = 0;
            const bool ok = cudaMemGetInfo(&fd, &td) == cudaSuccess;
            if (!ok) { (void) cudaGetLastError(); }
            ggml_cuda_set_device(device);
            if (ok && fd < GGML_CUDA_LOAD_ROOM_FORK && ggml_cuda_load_guard_trips(fd, GGML_CUDA_LOAD_ROOM_FORK, g_cuda_load_trips_fork[d].load(), 0)) {
                g_cuda_load_trips_fork[d].fetch_add(1);
                GGML_LOG_WARN("%s: CUDA%d has %zu MiB free, under the %zu MiB a kernel loaded on its first use may need, before the call's first split on CUDA%d: "
                    "CUDA's room grows before this graph runs\n", __func__, d, fd >> 20, GGML_CUDA_LOAD_ROOM_FORK >> 20, device);
                throw ggml_cuda_oom{d, 0, "room for a kernel loaded on its first use", -2.0};
            }
        }
    }
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (f >= GGML_CUDA_LOAD_ROOM_FORK) {
        g_cuda_load_trips_fork[device] = 0;
        return;
    }
    if (!ggml_cuda_load_guard_trips(f, GGML_CUDA_LOAD_ROOM_FORK, g_cuda_load_trips_fork[device].load(), ggml_backend_sched_gpu_ran_fork())) {
        return;   // a split of this call ran already (it cannot be taken back as never run), or the fourth trip in a row
    }
    g_cuda_load_trips_fork[device].fetch_add(1);
    GGML_LOG_WARN("%s: CUDA%d has %zu MiB free, under the %zu MiB a kernel loaded on its first use may need: CUDA's room grows before this graph runs\n", __func__,
        device, f >> 20, GGML_CUDA_LOAD_ROOM_FORK >> 20);
    throw ggml_cuda_oom{device, 0, "room for a kernel loaded on its first use", -2.0};   // -2: nothing of this graph ran (llama_context::decode takes the call back as never run)
}

#ifdef USE_CUDA_GRAPH
// fork: recorded graphs live 10 s after their last use, and every draft length records its own: Inkling 2 Mini + DSpark took 475 of CUDA's 800 MiB with them,
// 29 MiB without (2026-12-22). A dropped graph's memory does not go back to the card, only to the next graph: near the limit a new graph takes the place of the
// longest unused one. Graphs used within the last second stay: on a card that is always short the ones in turn would be recorded again at every call. false: the card is short and the graph must not be recorded (ggml_cuda_graph_may_record)
static bool ggml_cuda_graphs_trim_fork(ggml_backend_cuda_context * cuda_ctx, const void * keep) {
    static constexpr size_t want = 4 * GGML_CUDA_LOAD_ROOM_FORK;
    const int64_t now = ggml_time_us();
    const int device = cuda_ctx->device;
    if (!g_cuda_room_on_fork[device].load(std::memory_order_relaxed) && !g_cuda_trim_on_fork[device].load(std::memory_order_relaxed)) { return true; }
    size_t f = 0, t = 0;
    auto free_now = [&]() {   // --moe sim-vram: the simulated card's
        static const bool sim = getenv("GGML_SIM_VRAM_MB") != nullptr;
        if (sim) {
            ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device);
            ggml_backend_dev_memory(dev, &f, &t);
            f -= std::min(f, ggml_backend_pool_left_fork(dev));   // the pool's free blocks are not CUDA's
            return true;
        }
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) { return true; }
        (void) cudaGetLastError();
        return false;
    };
    const bool known = free_now();
    g_cuda_graph_tight_fork[device].store(known && f < want, std::memory_order_relaxed);
    if (!known || f >= want) { return true; }
    size_t n = 0;
    if (ggml_cuda_graph_may_record(f, want, 1)) {   // the longest unused graph's memory serves the new one; shorter than that a drop helps nobody
        std::vector<const void *> keys;
        std::vector<int64_t>      used_at;
        size_t live = 0, need = 0;   // the nodes of the recorded graphs, and of the graph about to run
        for (const auto & [key, g] : cuda_ctx->cuda_graphs) {
            keys.push_back(key);
            used_at.push_back(key == keep || g->instances.empty() || now - g->last_used_time < GGML_CUDA_GRAPH_BUSY_US ? -1 : g->last_used_time);
            if (key == keep) { need = g->node_props.size(); } else if (!g->instances.empty()) { live += g->node_props.size(); }
        }
        size_t peak = g_cuda_graph_peak_fork[device].load(std::memory_order_relaxed);
        if (live > peak) { g_cuda_graph_peak_fork[device].store(peak = live, std::memory_order_relaxed); }
        if (g_cuda_graph_place_fork.load(std::memory_order_relaxed) && ggml_cuda_graph_has_place(live, peak, need)) {
            n = 1;   // the place of a graph destroyed since the most were recorded: no drop
        } else if (const int i = ggml_cuda_graph_drop_pick(f, want, used_at); i >= 0) {
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            cuda_ctx->cuda_graphs.erase(keys[i]);
            n = 1;
        }
    }
    const bool may = ggml_cuda_graph_may_record(f, want, n);
    static std::atomic<int64_t> n_not[GGML_CUDA_MAX_DEVICES] = {};
    if (!may) {
        const int64_t k = ++n_not[device];
        if ((k & (k - 1)) == 0) {   // said at 1, 2, 4, 8, ...
            GGML_LOG_WARN("%s: CUDA%d has %zu MiB free, the last %zu MiB stay for kernels and scratch: %lld graph runs not recorded so far (%zu graphs known)\n", __func__, device, f >> 20,
                          want >> 20, (long long) k, cuda_ctx->cuda_graphs.size());
        }
    }
    return may;
}
// a recording the trim refused: counted for the cache when it asks for room (ggml_cuda_graph_asks_room). The table is read once per busy time at most: in a
// run of refusals this is called for every graph of every token
struct ggml_cuda_graph_short_fork { std::atomic<int64_t> since{0}, last{0}, looked{0}; std::atomic<bool> asks{false}; };
static ggml_cuda_graph_short_fork g_cuda_graph_short_fork[GGML_CUDA_MAX_DEVICES];
static void ggml_cuda_graph_refused_fork(ggml_backend_cuda_context * cuda_ctx) {
    auto & st = g_cuda_graph_short_fork[cuda_ctx->device];
    const int64_t now = ggml_time_us(), since = ggml_cuda_graph_short_since(st.since.load(), st.last.load(), now);
    if (since == now) { st.asks = false; st.looked = 0; }   // a new run of refusals
    st.since = since;
    st.last  = now;
    if (now - since >= GGML_CUDA_GRAPH_BUSY_US && now - st.looked.load() >= GGML_CUDA_GRAPH_BUSY_US) {
        st.looked = now;
        size_t n_rec = 0;
        for (const auto & [key, g] : cuda_ctx->cuda_graphs) { n_rec += !g->instances.empty(); }
        st.asks = ggml_cuda_graph_asks_room(now - since, n_rec);
        if (st.asks.load()) {
            GGML_LOG_WARN("%s: CUDA%d: recordings refused for %.1f s and no recorded graph to take the place of (%zu graphs known): they ask for room\n", __func__, cuda_ctx->device,
                          (now - since) / 1e6, cuda_ctx->cuda_graphs.size());
        }
    }
    if (st.asks.load(std::memory_order_relaxed)) { g_cuda_graph_asks_fork[cuda_ctx->device].fetch_add(1, std::memory_order_relaxed); }
}
#endif

// fork: a dry call (the preheat, ggml_backend_dry_fork): the graph is captured on the stream and thrown away. Capture loads every kernel it records and runs
// none (PC1 CUDA0 2026-12-16, CUDA_MODULE_LOADING=LAZY, 64 big kernels: capture +2 MiB of CUDA's own memory, the same as their real launch; a launch of the
// captured graph afterwards +0), so the preheat loads exactly the kernels of the run's shapes and leaves no data, no CUDA graph and no stream note behind. A
// graph with a node that waits on the host (ggml_cuda_graph_check_compability) cannot be captured: it is skipped and counted.
static std::atomic<int> g_cuda_dry_skipped_fork{0};   // graphs not captured (said once)
static enum ggml_status ggml_cuda_dry_capture_fork(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    if (!ggml_cuda_graph_check_compability(cgraph)) {
        if (g_cuda_dry_skipped_fork.fetch_add(1) == 0) {
            GGML_LOG_WARN("%s: CUDA%d: a graph of %d nodes waits on the host, its kernels load at its first real call\n", __func__, cuda_ctx->device, cgraph->n_nodes);
        }
        return GGML_STATUS_SUCCESS;
    }
    ggml_cuda_kernel_load_guard_fork(cuda_ctx->device, cgraph);
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
    }
    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    bool ok = true;
    try {
        ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, false, false, ggml_cuda_graph_get_key(cgraph));
    } catch (const ggml_cuda_oom &) {
        ok = false;   // no room for a temporary: the kernels recorded before it are loaded, the rest load at their first real call
    }
    cudaGraph_t g = nullptr;
    (void) cudaStreamEndCapture(cuda_ctx->stream(), &g);   // an invalidated capture returns no graph and an error, cleared below
    if (g != nullptr) { (void) cudaGraphDestroy(g); }
    (void) cudaGetLastError();
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }
    if (!ok && g_cuda_dry_skipped_fork.fetch_add(1) == 0) {
        GGML_LOG_WARN("%s: CUDA%d: a graph of %d nodes found no room for a temporary, its later kernels load at its first real call\n", __func__, cuda_ctx->device, cgraph->n_nodes);
    }
    return GGML_STATUS_SUCCESS;
}

// fork: the graphs of these backends run unrecorded. A step of a picture network is half a second of card work: recording it saved nothing (497 against 497 ms),
// its recordings filled CUDA's room and refused graphs made the step 545 ms (2026-12-27)
static std::mutex            g_cuda_no_recording_mu_fork;
static std::set<const void *> g_cuda_no_recording_of_fork;
static std::atomic<int>      g_cuda_no_recording_n_fork{0};
bool ggml_cuda_no_recording_fork(const ggml_backend_cuda_context * ctx);
bool ggml_cuda_no_recording_fork(const ggml_backend_cuda_context * ctx) {
    if (g_cuda_no_recording_n_fork.load(std::memory_order_relaxed) == 0) { return false; }
    std::lock_guard<std::mutex> lk(g_cuda_no_recording_mu_fork);
    return g_cuda_no_recording_of_fork.count(ctx) > 0;
}
static void ggml_backend_cuda_no_recording_fork(ggml_backend_t backend, bool on) {
    std::lock_guard<std::mutex> lk(g_cuda_no_recording_mu_fork);
    if (on) { g_cuda_no_recording_of_fork.insert(backend->context); } else { g_cuda_no_recording_of_fork.erase(backend->context); }
    g_cuda_no_recording_n_fork = (int) g_cuda_no_recording_of_fork.size();
}

static enum ggml_status ggml_backend_cuda_graph_compute_body(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (ggml_backend_dry_fork()) {
        ggml_cuda_set_device(cuda_ctx->device);
        return ggml_cuda_dry_capture_fork(cuda_ctx, cgraph);
    }
    const uint64_t ev_c0 = GGML_EV_ON(GGML_EV_SCHED) ? ggml_evlog_now() : 0;   // dev (-ev sched): the host time of the check, then of the run/capture/launch

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);
    bool graph_warms = false;   // fork: this run is the graph's warmup, the next with the same tensors records it (g_cuda_graph_wait_fork)

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled() && !ggml_cuda_no_recording_fork(cuda_ctx) && !ggml_cuda_graph_oom_disabled(graph_key)) {   // fork: not one whose instantiation ran out of VRAM (ggml_cuda_graph_oom_disabled)
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed && !(ggml_cuda_chain_share_fork::limit() > 0 && ggml_cuda_chain_book_fork::get().due(cuda_ctx->device, cgraph))) {   // fork: its kernels are timed once first
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
            graph_warms = !use_cuda_graph;   // fork
        }
    }
#endif // USE_CUDA_GRAPH

#ifdef USE_CUDA_GRAPH
    if ((!use_cuda_graph || cuda_graph_update_required) && !ggml_cuda_no_recording_fork(cuda_ctx)) {   // before the capture: it waits for the stream
        const bool may = ggml_cuda_graphs_trim_fork(cuda_ctx, graph_key);
        if (!may && use_cuda_graph && cuda_ctx->cuda_graph(graph_key)->instances.empty()) {   // runs unrecorded
            use_cuda_graph = false;
            cuda_graph_update_required = false;
            ggml_cuda_graph_refused_fork(cuda_ctx);
        }
    }
    if (graph_warms) { g_cuda_graph_wait_fork[cuda_ctx->device].fetch_add(1, std::memory_order_relaxed); }
    if (use_cuda_graph && cuda_graph_update_required) {   // a recording ends the run of refusals
        g_cuda_graph_recs_fork[cuda_ctx->device].fetch_add(1, std::memory_order_relaxed);
        g_cuda_graph_short_fork[cuda_ctx->device].since = 0;
    }
#endif
    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    const uint64_t ev_c1 = ev_c0 ? ggml_evlog_now() : 0;
    if (ev_c0) { ggml_evlog_rec(GGML_EV_SCHED, "cuda check", ev_c0, ev_c1, (int64_t) use_cuda_graph * 2 + cuda_graph_update_required, ggml_graph_n_nodes(cgraph)); }
    g_cuda_chunks_run = 0;
    g_cuda_oom_node   = nullptr;
    struct chain_judge_fork {   // fork: after the call; weighed again each time the calls have doubled, by then the graphs that matter were timed and have their weight
        ggml_backend_cuda_context * c; const ggml_cgraph * g;
        void operator()() const {
            if (ggml_cuda_chain_share_fork::limit() <= 0) { return; }
            ggml_cuda_chain_book_fork & book = ggml_cuda_chain_book_fork::get();
            book.called(c->device, g);
            if (!book.time_to_look()) { return; }
            GGML_LOG_INFO("chains of kernels: %d %% of the work so far is in graphs that were timed\n", book.known_percent());
#ifdef _WIN32
            book.write(ggml_backend_cuda_get_device_count(), _getpid());
#else
            book.write(ggml_backend_cuda_get_device_count(), (int) getpid());
#endif
            if (!book.time_to_judge()) { return; }
            for (int d = 0; d < ggml_backend_cuda_get_device_count(); ++d) {
                for (bool few : { true, false }) {
                    const ggml_cuda_chain_share_fork s = book.all(d, few);
                    if (s.share() <= 0) { continue; }
                    std::string l = s.line(d, few ? "passes of up to 8 tokens" : "longer passes");
                    if (s.share() <= ggml_cuda_chain_share_fork::limit()) { GGML_LOG_WARN("%s\n", l.c_str()); continue; }
                    l += ", over the limit of " + std::to_string(ggml_cuda_chain_share_fork::limit()) + " %";
                    GGML_LOG_ERROR("%s\n", l.c_str());
                    if (getenv("LLAMA_STRICT_FORK") && atoi(getenv("LLAMA_STRICT_FORK")) != 0) { GGML_ABORT("%s", l.c_str()); }
                }
            }
        }
    } chain_judge{ cuda_ctx, cgraph };
    struct in_compute_t { in_compute_t() { g_cuda_in_compute++; } ~in_compute_t() { g_cuda_in_compute--; } } in_compute;
    try {
        if (!use_cuda_graph || cuda_graph_update_required) {
            ggml_cuda_kernel_load_guard_fork(cuda_ctx->device, cgraph);   // fork: a graph that may load kernels needs room for their code first
        }
        {   // fork: host time of the launches by kind, one line every 8192 calls (W10 Ergo: 6.5 s a 1044-split graph in launches early on; captures or the stream?)
            const int64_t tc0 = ggml_time_us();
            ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
            chain_judge();
            static int64_t s_us[3] = {0}, s_n[3] = {0}, s_calls = 0;
            const int k = !use_cuda_graph ? 0 : cuda_graph_update_required ? 1 : 2;
            s_us[k] += ggml_time_us() - tc0; s_n[k]++;
            if (++s_calls % 8192 == 0) {
                GGML_LOG_WARN("cuda launches: last 8192 calls: no graph %lld (%.0f ms), capture %lld (%.0f ms), replay %lld (%.0f ms)\n",
                        (long long) s_n[0], s_us[0]/1e3, (long long) s_n[1], s_us[1]/1e3, (long long) s_n[2], s_us[2]/1e3);
                s_us[0] = s_us[1] = s_us[2] = s_n[0] = s_n[1] = s_n[2] = 0;
            }
        }
        if (ev_c0) { ggml_evlog_rec(GGML_EV_SCHED, !use_cuda_graph ? "cuda run (no graph)" : cuda_graph_update_required ? "cuda capture" : "cuda replay", ev_c1, ggml_evlog_now(), (int64_t) use_cuda_graph * 2 + cuda_graph_update_required, ggml_graph_n_nodes(cgraph)); }
    } catch (const ggml_cuda_oom & e) {
        ggml_cuda_oom_reset(cuda_ctx, e, use_cuda_graph && cuda_graph_update_required, graph_key);
        // CUDA's own memory (fit < 0): ops before it may have run (a recurrent state updated in place), so the caller takes the call back
        if (e.bytes != 0 || g_cuda_chunks_run > 0 || e.fit < 0) {
            return ggml_cuda_oom_report(cuda_ctx, e);
        }
        // Only the CUDA graph did not fit and nothing of this graph has run yet (its kernels were captured, not launched): it runs here and now without
        // one, since a direct evaluation needs no executable, and the caller never sees the error (the MiMo case above: a 128-token startup call). A
        // chunk that already ran cannot be run twice (models with a recurrent state update it in place): then the caller takes its call back instead.
        GGML_LOG_WARN("%s: CUDA graph instantiation ran out of VRAM on device %d: %s\n", __func__, cuda_ctx->device, ggml_cuda_graph_oom_disabled(graph_key) ?
                "this graph runs without a CUDA graph from now on (third failure)" : "this call runs without it, CUDA's room grows and it is captured again at its next call");
        g_cuda_last_oom = e;   // counted all the same: libllama stores the VRAM need for the next start (llama_moe_cache_vram_oom_fork)
        g_cuda_oom_count.fetch_add(1);
#ifdef USE_CUDA_GRAPH
        {   // fork: the other shapes' executables give their memory back (each lives 10 s after its last use; the planner's rotation makes a new shape
            // every few calls: Inkling-2-Mini CUDA1 2026-12-15, CUDA's memory outside the pool 6 -> 248 MiB in 13 calls, 967 failed instantiations, then a
            // kernel load failed and the request with it). Their shapes are captured again when they come back.
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            size_t dropped = 0;
            for (auto it = cuda_ctx->cuda_graphs.begin(); it != cuda_ctx->cuda_graphs.end(); ) {
                if (it->first != graph_key) { it = cuda_ctx->cuda_graphs.erase(it); ++dropped; } else { ++it; }
            }
            if (dropped > 0) { GGML_LOG_WARN("%s: dropped %zu cached CUDA graphs of other shapes on device %d to give their memory back\n", __func__, dropped, cuda_ctx->device); }
        }
#endif
        try {
            ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, false, false, graph_key);
        } catch (const ggml_cuda_oom & e2) {
            ggml_cuda_oom_reset(cuda_ctx, e2, false, graph_key);
            return ggml_cuda_oom_report(cuda_ctx, e2);
        }
    }

    // [TAG_CONVERT_SCRATCH]
    cuda_ctx->convert_scratch_clear();

    return GGML_STATUS_SUCCESS;
}

#ifdef USE_CUDA_GRAPH
// fork: records the pieces of a token (graphs: card j's piece i at [j * n_pieces + i]) with the merges between them, one capture a card, cut into chunks at piece ends. Every chunk
// of both cards is instantiated here and none launched: a merge waits for the other card's, so a chunk that failed after its partner ran would leave that card waiting for ever.
// false: these pieces cannot be recorded, or the card has no room for the graphs. Nothing ran.
// between (may be null): the caller queues copies of its own, on the cards' queues or on ones that wait for events of them. step 0: before piece i, 1: before piece i, the first of a
// capture, which may wait for no event of the capture before, 2: behind piece i, the last of a capture: every other queue has to be waited for
typedef void (*ggml_cuda_between_fork)(void * ud, size_t i, int step);
static bool ggml_cuda_comm_record_fork(ggml_backend_cuda_comm_context * c, ggml_cgraph ** graphs, size_t n_pieces, ggml_cuda_between_fork between, void * ud) {
    const size_t n_dev = c->backends.size();
    const auto ctx_of   = [&](size_t j) { return static_cast<ggml_backend_cuda_context *>(c->backends[j]->context); };
    const auto piece_of = [&](size_t j, size_t i) { return graphs[j * n_pieces + i]; };
    if (ggml_cuda_info().device_count > ggml_cuda_info().physical_device_count || g_op_prof_every > 0 || !ggml_cuda_graph().is_enabled()) {
        return false;   // two devices on one card would wait for each other in turn
    }
    std::vector<int> nodes(n_pieces);
    int n_nodes = 0;
    for (size_t i = 0; i < n_pieces; ++i) {
        for (size_t j = 0; j < n_dev; ++j) {
            ggml_cgraph * g = piece_of(j, i);
            ggml_cuda_set_device(c->dev_ids[j]);
            if (g->n_nodes == 0 || !ggml_cuda_graph_check_compability(g)) { return false; }
            const ggml_tensor * t = g->nodes[g->n_nodes - 1], * t0 = piece_of(0, i)->nodes[piece_of(0, i)->n_nodes - 1];
            if (i + 1 < n_pieces && (!ggml_cuda_ar_can_record_fork(c->ar_pipeline, t) || t->type != t0->type || ggml_nelements(t) != ggml_nelements(t0))) { return false; }
        }
        nodes[i] = piece_of(0, i)->n_nodes;
        n_nodes += nodes[i];
    }
    for (size_t j = 0; j < n_dev; ++j) {
        ggml_cuda_set_device(c->dev_ids[j]);
        if (!ggml_cuda_graphs_trim_fork(ctx_of(j), nullptr)) { return false; }
    }
    if (!ggml_cuda_ar_record_open_fork(c->ar_pipeline)) { return false; }

    // one thread launches every chunk on both cards: a card waits for two launch calls at the start
    const int chunk_size = ggml_cuda_graph_chunk_size();
    ggml_cuda_ramp_cost cost = ggml_cuda_ramp_cost_default();
    cost.launch_base     *= (double) n_dev;
    cost.launch_per_node *= (double) n_dev;
    const std::vector<int> cuts = ggml_cuda_ramp_cuts(nodes, ggml_cuda_ramp_first(chunk_size, n_nodes, cost), chunk_size);

    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
    }
    struct hold_t {
        hold_t()  { g_cuda_in_compute++; g_cuda_chunks_run = 0; g_cuda_oom_node = nullptr; }
        ~hold_t() {
            g_cuda_in_compute--;
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) { ggml_cuda_lock_cv.notify_all(); }
        }
    } hold;
    const auto begin = [&] {
        for (size_t j = 0; j < n_dev; ++j) {
            ggml_cuda_set_device(c->dev_ids[j]);
            CUDA_CHECK(cudaStreamBeginCapture(ctx_of(j)->stream(), cudaStreamCaptureModeRelaxed));
        }
    };
    const auto end = [&](bool ok) {
        for (size_t j = 0; j < n_dev; ++j) {
            ggml_cuda_set_device(c->dev_ids[j]);
            cudaGraph_t     g = nullptr;
            cudaGraphExec_t x = nullptr;
            ok = cudaStreamEndCapture(ctx_of(j)->stream(), &g) == cudaSuccess && ok;
            ok = ok && ggml_cuda_graph_instantiate_fork(&x, g) == cudaSuccess;
            if (ok) { c->rec.chunks[j].push_back(x); }
            if (g != nullptr) { (void) cudaGraphDestroy(g); }
        }
        (void) cudaGetLastError();
        return ok;
    };
    bool ok = true;
    begin();
    try {
        for (size_t i = 0, k = 0; i < n_pieces && ok; ++i) {
            ggml_tensor * last[GGML_CUDA_MAX_DEVICES];
            if (between) { between(ud, i, i == 0 || (k > 0 && (int) i == cuts[k - 1]) ? 1 : 0); }
            for (size_t j = 0; j < n_dev; ++j) {
                ggml_cgraph * g = piece_of(j, i);
                ggml_cuda_set_device(c->dev_ids[j]);
                ggml_cuda_graph_evaluate_and_capture(ctx_of(j), g, false, false, ggml_cuda_graph_get_key(g));   // node by node, into the open capture
                ctx_of(j)->convert_scratch_clear();
                last[j] = g->nodes[g->n_nodes - 1];
            }
            if (i + 1 < n_pieces) { ggml_cuda_ar_merge_recorded_fork(c->ar_pipeline, c->backends.data(), last); }
            if ((int) i + 1 == cuts[k]) {
                if (between) { between(ud, i, 2); }
                ++k;
                ok = end(true);
                if (ok && i + 1 < n_pieces) { begin(); }
            }
        }
    } catch (const ggml_cuda_oom &) {
        ok = end(false);
    }
    return ok;
}

// fork: a token of the joint device (ggml-backend-meta.cpp), which cuts its graph at every merge of the two halves. Each piece and each merge was a call of its own: ~44 us a merge,
// 121 merges a token on Gemma 4 31B (5.3 of 20 ms, 2026-12-25), about half of it the launches and the events around it. A graph that comes a second time unchanged (uid) is recorded
// whole, merges included, and replayed from then on. graphs: card j's piece i at [j * n_pieces + i]. false: not for this path, nothing ran. GGML_CUDA_MERGE_GRAPH=0 (--moe merge-graph=0): off
static bool ggml_backend_cuda_comm_graphs_between_fork(void * comm_ctx_v, ggml_cgraph ** graphs, size_t n_pieces, uint64_t uid, ggml_cuda_between_fork between, void * ud) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MERGE_GRAPH"); return e == nullptr || atoi(e) != 0; }();
    auto * c = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (!on || c->ar_pipeline == nullptr || uid == 0 || n_pieces < 2 || ggml_backend_dry_fork()) { return false; }
    if (between && ggml_backend_dma_hook_fork()) { return false; }   // the ledger's callbacks around a copy run once
    const auto ctx_of = [&](size_t j) { return static_cast<ggml_backend_cuda_context *>(c->backends[j]->context); };
    ggml_cuda_comm_rec_fork & rec = c->rec;
    bool same = rec.uid == uid;
    for (size_t j = 0; j < c->backends.size(); ++j) {
        const ggml_cuda_graph_scratch_fork now = ggml_cuda_scratch_now_fork(ctx_of(j));
        same = same && rec.scratch[j] == now.base && rec.scratch_cap[j] == now.cap;
    }
    if (!same) {
        c->rec_drop();
        for (size_t j = 0; j < c->backends.size(); ++j) {
            const ggml_cuda_graph_scratch_fork now = ggml_cuda_scratch_now_fork(ctx_of(j));
            rec.scratch[j]     = now.base;
            rec.scratch_cap[j] = now.cap;
        }
        const int64_t t0 = ggml_time_us();
        const bool ok = ggml_cuda_comm_record_fork(c, graphs, n_pieces, between, ud);
        if (!ok) { c->rec_drop(); }
        rec.uid = uid;   // a graph that could not be recorded is not tried again
        static std::atomic<int> said{0};
        if (said.fetch_add(1) < 6) {
            GGML_LOG_WARN("%s: a graph of %zu pieces with a merge of the two cards between them: %s (%.1f ms)\n", __func__, n_pieces,
                    ok ? (std::to_string(rec.chunks[0].size()) + " recorded chunks a card, merges included").c_str() : "piece by piece", (ggml_time_us() - t0) / 1e3);
        }
    }
    if (rec.chunks[0].empty()) { return false; }
    // both cards get chunk k before either gets the next: a card waits inside its chunk for the merges of the other's
    for (size_t k = 0; k < rec.chunks[0].size(); ++k) {
        for (size_t j = 0; j < c->backends.size(); ++j) {
            ggml_cuda_set_device(c->dev_ids[j]);
            CUDA_CHECK(cudaGraphLaunch(rec.chunks[j][k], ctx_of(j)->stream()));
        }
    }
    return true;
}
static bool ggml_backend_cuda_comm_graphs_fork(void * comm_ctx_v, ggml_cgraph ** graphs, size_t n_pieces, uint64_t uid) {
    return ggml_backend_cuda_comm_graphs_between_fork(comm_ctx_v, graphs, n_pieces, uid, nullptr, nullptr);
}
#endif // USE_CUDA_GRAPH

// fork: dev event log 'gpu' spans (ggml-evlog-fork.h): an event pair around each graph on its stream, read back later without waiting (cudaEventQuery), so the
// card's own start/end land on the host clock beside the host spans. Clock: a reference event synchronized while nothing is pending, re-taken every 2 s
// (cudaEventElapsedTime is float ms). a0 = nodes, a1 = device.
struct ev_gpu_pair { cudaEvent_t e0, e1; int nodes; int ref; };
struct ev_gpu_dev {
    std::vector<ev_gpu_pair> pending;
    std::vector<cudaEvent_t> free_ev;
    cudaEvent_t ref[2] = {nullptr, nullptr};
    uint64_t    ref_ns[2] = {0, 0};
    int         cur = -1;
};
static ev_gpu_dev g_ev_gpu[GGML_CUDA_MAX_DEVICES];
static std::mutex g_ev_gpu_mu;

static cudaEvent_t ev_gpu_take(ev_gpu_dev & D) {
    if (!D.free_ev.empty()) { cudaEvent_t e = D.free_ev.back(); D.free_ev.pop_back(); return e; }
    cudaEvent_t e; CUDA_CHECK(cudaEventCreate(&e)); return e;
}

static void ev_gpu_drain(ev_gpu_dev & D, int device) {
    size_t k = 0;
    for (; k < D.pending.size(); ++k) {
        ev_gpu_pair & P = D.pending[k];
        if (cudaEventQuery(P.e1) != cudaSuccess) { break; }   // in order on one stream: the first unfinished ends the scan
        float m0 = 0, m1 = 0;
        cudaEventElapsedTime(&m0, D.ref[P.ref], P.e0);
        cudaEventElapsedTime(&m1, D.ref[P.ref], P.e1);
        ggml_evlog_rec(GGML_EV_GPU, "gpu graph", D.ref_ns[P.ref] + (uint64_t) (m0 * 1e6), D.ref_ns[P.ref] + (uint64_t) (m1 * 1e6), P.nodes, device);
        D.free_ev.push_back(P.e0); D.free_ev.push_back(P.e1);
    }
    D.pending.erase(D.pending.begin(), D.pending.begin() + k);
    (void) cudaGetLastError();   // a query of an unfinished event leaves cudaErrorNotReady
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    if (!GGML_EV_ON(GGML_EV_GPU)) { return ggml_backend_cuda_graph_compute_body(backend, cgraph); }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    std::lock_guard<std::mutex> lk(g_ev_gpu_mu);
    ev_gpu_dev & D = g_ev_gpu[cuda_ctx->device];
    ev_gpu_drain(D, cuda_ctx->device);
    const uint64_t now = ggml_evlog_now();
    if (D.cur < 0 || (D.pending.empty() && now - D.ref_ns[D.cur] > 2000000000ull)) {
        const int r = D.cur < 0 ? 0 : 1 - D.cur;
        if (!D.ref[r]) { CUDA_CHECK(cudaEventCreate(&D.ref[r])); }
        CUDA_CHECK(cudaEventRecord(D.ref[r], cuda_ctx->stream()));
        CUDA_CHECK(cudaEventSynchronize(D.ref[r]));   // nothing pending: the stream is (nearly) idle, this wait is short
        D.ref_ns[r] = ggml_evlog_now();
        D.cur = r;
    }
    ev_gpu_pair P = { ev_gpu_take(D), ev_gpu_take(D), cgraph->n_nodes, D.cur };
    CUDA_CHECK(cudaEventRecord(P.e0, cuda_ctx->stream()));
    const enum ggml_status st = ggml_backend_cuda_graph_compute_body(backend, cgraph);
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaEventRecord(P.e1, cuda_ctx->stream()));
    D.pending.push_back(P);
    return st;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;
    ggml_cuda_set_device(cuda_ctx->device);   // fork (bug-log 54): this card's stream; code before can leave another card current (test-cuda-device-fork)

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        ggml_cuda_set_device(cuda_ctx->device);   // fork (bug-log 54): this card's stream; code before can leave another card current (test-cuda-device-fork)
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

// fork: views (view, reshape, permute, transpose) that read only leaves or other such views compute nothing and wait on nothing: moved to the front of the
// graph, so they no longer sit inside the patterns the fusers match. The KV cache's per-layer tensors are views of a pooled buffer, so each store had a
// VIEW node (cache_k_lN) between its data and its SET_ROWS: rope + set_rows, the Hadamard rotation chains and the value stores never fused (MiMo decode).
static void ggml_cuda_hoist_leaf_views_fork(ggml_cgraph * cgraph) {
    std::unordered_set<const ggml_tensor *> in_graph, hoisted;
    for (int i = 0; i < cgraph->n_nodes; ++i) { in_graph.insert(cgraph->nodes[i]); }
    std::vector<ggml_tensor *> front, rest;
    front.reserve(cgraph->n_nodes); rest.reserve(cgraph->n_nodes);
    // the first node stays first: the scheduler names a split by its first node (the cstream upload wait, the staged expert upload of a MUL_MAT_ID split);
    // a view moved in front of it hid the split, its matmul read blocks still being uploaded (NaN on Qwen3.8 at 8 GB, b18685)
    if (cgraph->n_nodes > 0) { front.push_back(cgraph->nodes[0]); }
    for (int i = 1; i < cgraph->n_nodes; ++i) {
        ggml_tensor * t = cgraph->nodes[i];
        bool leafy = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
        for (int s = 0; s < GGML_MAX_SRC && leafy; ++s) {
            leafy = !t->src[s] || !in_graph.count(t->src[s]) || hoisted.count(t->src[s]);
        }
        // a matrix in RAM that the matrix split sends with the piece that reads it: its view stays there, or the first piece would hold them all. One row lies on every card
        leafy = leafy && !(t->view_src && t->view_src->buffer && ggml_backend_buffer_is_host(t->view_src->buffer) && ggml_nrows(t->view_src) > 1);
        if (leafy) { hoisted.insert(t); front.push_back(t); } else { rest.push_back(t); }
    }
    if (front.size() <= 1) {   // nothing moved
        return;
    }
    int k = 0;
    // a norm or the experts' products at the front keep what belongs to them (weight, bias, sum): with the views between, the first layer's norm was never fused
    size_t lead = ggml_cuda_lead_fork(front[0], rest, hoisted, in_graph);
    if (lead > 0 && !ggml_cuda_fuse_on_fork("first-norm")) { lead = 0; }
    cgraph->nodes[k++] = front[0];
    for (size_t i = 0; i < lead; ++i)             { cgraph->nodes[k++] = rest[i]; }
    for (size_t i = 1; i < front.size(); ++i)     { cgraph->nodes[k++] = front[i]; }
    for (size_t i = lead; i < rest.size(); ++i)   { cgraph->nodes[k++] = rest[i]; }
}

// GGML_CUDA_GRAPH_OPT=1 turns on the concurrent stream interleave of graph_optimize
static bool ggml_cuda_graph_opt_enabled() {
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_GRAPH_OPT", 0) == 1;
    return enabled;
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_internal_async_reorder(cgraph);

    if (!ggml_cuda_fusion_disabled()) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);

        // the concurrent-stream reordering can move the matmuls past the end of the scratch lifetime
        if (!ggml_cuda_graph_opt_enabled()) {
            ggml_cuda_convert_add_scratch(cgraph, params);
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    if (!ggml_cuda_graph_opt_enabled()) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

// fork: a batched pass (a matmul over 128 or more tokens) is not reordered: the hoist cost Ling32 9% prompt speed on a 9216-token pass (bisect 2026-12-13), and the fusers it unblocks
// are decode patterns; grouped matvecs (below) are of at most four tokens, and moved together their outputs would stay allocated longer
static bool ggml_cuda_batched_fork(const ggml_cgraph * cgraph) {
    bool batched = false;
    for (int i = 0; i < cgraph->n_nodes && !batched; ++i) {
        const ggml_tensor * t = cgraph->nodes[i];
        // the experts' weighted sum of a pass is a split of its own, with no matmul: over two cards it also holds a view of the other card's sum, and that view moved in behind the MUL
        // parted it from its own views, so the first card never fused the sum (Flash-Next, 13696 tokens: 420 ms against 88, 2026-12-26)
        batched = t->src[1] && ((t->op == GGML_OP_MUL_MAT && t->src[1]->ne[1] >= 128) || (t->op == GGML_OP_MUL && t->ne[2] >= 128) ||
                                (t->op == GGML_OP_MUL_MAT_ID && t->src[1]->ne[2] >= 128));
    }
    return batched;
}

// graph_optimize with the MMVQ group reorder, which GGML_CUDA_DISABLE_FUSION=1 turns off
static void ggml_backend_cuda_graph_optimize_mmvq_groups(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    static const bool hoist = !getenv("GGML_CUDA_HOIST_VIEWS") || atoi(getenv("GGML_CUDA_HOIST_VIEWS")) != 0;
    const bool batched = ggml_cuda_batched_fork(cgraph);
    if (hoist && !batched) {
        ggml_cuda_hoist_leaf_views_fork(cgraph);
    }
    if (!ggml_cuda_fusion_disabled() && ggml_cuda_fuse_on_fork("gates-to-products")) {
        ggml_cuda_sink_gates_fork(cgraph);
    }
    // without the interleave the reorder runs first, so the deps pass and the convert scratch lifetimes see the final order
    if (!batched && !ggml_cuda_fusion_disabled() && !ggml_cuda_graph_opt_enabled()) {
        ggml_cuda_fusion_reorder_mul_mat_vec_q(cuda_ctx, cgraph);
    }
    ggml_backend_cuda_graph_optimize(backend, cgraph, params);
    // with GGML_CUDA_GRAPH_OPT=1 (no convert scratch) the reorder runs after the interleave, and only if it added no concurrent events
    if (!ggml_cuda_fusion_disabled() && ggml_cuda_graph_opt_enabled() && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_fusion_reorder_mul_mat_vec_q(cuda_ctx, cgraph)) {
        // the reorder can make other fusions adjacent, add their alloc deps for the new order (deps may repeat a tensor)
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);
    }
}

// fork: the same reorders for a graph no scheduler gives to graph_optimize: the matrix split cuts it into the cards' graphs itself (ggml-matrix-split-fork.cpp)
static void ggml_backend_cuda_group_matvecs_fork(ggml_backend_t backend, ggml_cgraph * cgraph) {
    if (!ggml_cuda_fusion_disabled() && !ggml_cuda_batched_fork(cgraph)) {
        ggml_cuda_hoist_leaf_views_fork(cgraph);
        ggml_cuda_fusion_reorder_mul_mat_vec_q((ggml_backend_cuda_context *) backend->context, cgraph);
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize_mmvq_groups,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP) || defined(GGML_USE_HGGC)
}

// fork: pins a range in place that already holds its data (the RAM pool's chunks: read from the SSD first, the read faulted their pages in, so this only pins them;
// PC1 90 GiB read then pinned per GiB 16.8 s against 27.3 s populated and pinned first). Mapped and portable like the fork's other pinned host memory.
static bool ggml_backend_cuda_pin_range_fork(void * p, size_t n) {
    const cudaError_t err = cudaHostRegister(p, n, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: %.1f MiB not pinned: %s\n", __func__, n / 1048576.0, cudaGetErrorString(err));
        return false;
    }
    return true;
}

static void ggml_backend_cuda_unpin_range_fork(void * p) {
    if (cudaHostUnregister(p) != cudaSuccess) { (void) cudaGetLastError(); }   // a range that was refused: nothing to undo
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

// fork: cudaGetDeviceProperties fills a big struct and costs about 1.5 ms with the CUDA 12 runtime (CUDA 13 answers from a cache). The device type and the
// memory query are asked per graph by the scheduler and per step by the expert cache (43,801 calls in 8 tokens, 96% of the run), and only need this one
// field, so it is read once per device.
static bool ggml_cuda_device_integrated(int physical_id) {
    static std::atomic<int> known[64];   // 0 = not read yet, 1 = discrete, 2 = integrated
    if (physical_id < 0 || physical_id >= 64) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));
        return prop.integrated != 0;
    }
    int v = known[physical_id].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));
        v = prop.integrated ? 2 : 1;
        known[physical_id].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

#if defined(_WIN32) && defined(GGML_USE_HIP)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")
#undef small   // rpcndr.h: char
// fork: the HIP runtime on Windows reports an integrated GPU's memory wrong. Radeon 780M on 32 GiB of RAM: 12528 MiB total, free falls 2 MiB per MiB allocated
// and reads 0 after 6 GiB, while 15 GiB really allocate; the fit then moved tensors to the CPU (Qwen3.6 35B decode 47.8-49.9 ms/token against 43.8-44.0 with
// -fit off) and the prompt pass shrank to 512. Windows' own figures for the adapter are the real ones: what it may hold (dedicated plus shared memory, what
// Vulkan reports for the same card) and this process's budget minus its use in both segments. False when no DXGI adapter has the device's LUID.
static bool ggml_hip_win_igpu_memory(int physical_id, size_t * free, size_t * total) {
    struct adapter { IDXGIAdapter3 * a = nullptr; size_t total = 0; };
    static std::mutex mu;
    static std::map<int, adapter> known;   // kept for the life of the process
    std::lock_guard<std::mutex> lock(mu);
    auto it = known.find(physical_id);
    if (it == known.end()) {
        adapter found;
        cudaDeviceProp prop;
        IDXGIFactory1 * fac = nullptr;
        if (cudaGetDeviceProperties(&prop, physical_id) == cudaSuccess && SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void **) &fac))) {
            IDXGIAdapter1 * a = nullptr;
            for (UINT i = 0; !found.a && fac->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
                DXGI_ADAPTER_DESC1 d;
                if (SUCCEEDED(a->GetDesc1(&d)) && memcmp(&d.AdapterLuid, prop.luid, sizeof(d.AdapterLuid)) == 0 &&
                    SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), (void **) &found.a))) {
                    found.total = d.DedicatedVideoMemory + d.SharedSystemMemory;
                }
                a->Release();
            }
            fac->Release();
        }
        it = known.emplace(physical_id, found).first;
    }
    DXGI_QUERY_VIDEO_MEMORY_INFO l, s;
    if (!it->second.a || FAILED(it->second.a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &l)) ||
        FAILED(it->second.a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &s))) {
        return false;
    }
    *free  = (size_t) ((l.Budget > l.CurrentUsage ? l.Budget - l.CurrentUsage : 0) + (s.Budget > s.CurrentUsage ? s.Budget - s.CurrentUsage : 0));
    *total = it->second.total;
    return true;
}
#endif // defined(_WIN32) && defined(GGML_USE_HIP)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    std::shared_lock<std::shared_mutex> kmeasure_wait(g_kmeasure_mu);   // fork: not while the kernels' measure holds them for a moment (ggml_cuda_kmeasure_fork)
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = ggml_cuda_device_integrated(ggml_cuda_get_physical_device(ctx->device)) || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

#if defined(_WIN32) && defined(GGML_USE_HIP)
    if (ggml_cuda_device_integrated(ggml_cuda_get_physical_device(ctx->device))) {
        size_t f = 0, t = 0;
        if (ggml_hip_win_igpu_memory(ggml_cuda_get_physical_device(ctx->device), &f, &t)) {
            *free  = f;
            *total = t;
        }
    }
#endif // defined(_WIN32) && defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
                            (op->src[0]->type == GGML_TYPE_BF16 || !ggml_is_contiguous(op->src[0]))) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (op->type != GGML_TYPE_F32) {
                    return false;   // fork: an F32 result only; upstream 77e37107f8's BF16 result (ggml_set_type) runs on the CPU, no model asks for it
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, b->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_HIP
                if (!ggml_cuda_info().devices[dev_ctx->device].blas_ok) {
                    // no rocBLAS kernels for this GPU (gfx1103): only what the dispatch sends to the fork's own kernels; the rest runs on the CPU
                    // instead of ending the process (Qwen3.6 35B float tensors at a 2k-token batch)
                    const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                    const int ws = ggml_cuda_info().devices[dev_ctx->device].warp_size;
                    if (b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                        return false;
                    }
                    if (op->op == GGML_OP_MUL_MAT_ID) {
                        if (!ggml_is_quantized(a->type)) {
                            return false;
                        }
                    } else if (!(ggml_cuda_should_use_mmvf(a, b->type, cc, ws, b->ne[1], /*mul_mat_id =*/ false) ||
                                 ggml_cuda_mul_mat_vec_f_chunked_ok(a, b, op, cc, ws) ||
                                 ggml_cuda_should_use_mmf(a->type, cc, ws, a->ne, a->nb, b->ne[1], false) ||
                                 ggml_cuda_should_use_mmvq(a->type, cc, b->ne[1]) ||
                                 ggml_cuda_should_use_mmq(a->type, cc, b->ne[1], 0))) {
                        return false;
                    }
                }
#endif // GGML_USE_HIP
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_PTQ1_0:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_PTQ1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_TBQ3_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_TBQ3_0) || (src0_type == GGML_TYPE_TBQ3_0 && src1_type == GGML_TYPE_F32)) {   // fork
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT32_MAX - 1024;
        case GGML_OP_COUNT_EQUAL:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16/BF16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   ) || (   // fork: strided views of whole-block rows go through the byte kernel (concat.cu, DeepSeek 4.1 q8_0 KV window)
                                       op->src[0]->nb[0] == ggml_type_size(src0_type) &&
                                       op->src[1]->nb[0] == ggml_type_size(src0_type) &&
                                       op->nb[0] == ggml_type_size(src0_type)
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
            if (op->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
#ifndef GGML_CUDA_USE_CUB
            // bitonic path: the row padded to a power of 2 must fit in an int
            return op->src[0]->ne[0] <= (1 << 30);
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_LEAKY_RELU:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type;
        case GGML_OP_DSV4_HC_POST:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type && op->src[2]->type == op->type &&
                (op->src[3] == nullptr || op->src[3]->type == op->type);
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CUMSUM:
            // only F32 is implemented, and rows must be contiguous (same as the CPU implementation)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_FILL:
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_MOE_BELL:
        case GGML_OP_MOE_ROWS:
            return ggml_cuda_moe_bell_supported(op);
        case GGML_OP_REL_BIAS_MASK:
            return true;
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

// fork: from how many rows on a product with a weight in RAM is computed on a card, set by the planner (--moe dense-ram=sent: 1, a single token too). 0: as the environment says
static int g_offload_min_fork = 0;
static void ggml_backend_cuda_offload_min_fork(int n) { g_offload_min_fork = n; }

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= (g_offload_min_fork > 0 ? g_offload_min_fork : dev_ctx->op_offload_min_batch_size);
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// Fork: host->device copy of one slice WITHOUT the synchronisation that ggml_backend_tensor_set ends with. The expert-cache workers upload one expert at a time
// (3 tensors of about 1-2 MB); with the sync after every copy a GLM prompt of 1641 tokens made 34k cudaStreamSynchronize calls (9.7 s of API time over the
// worker threads, nsys) and kept every worker waiting for its own copy before it could queue the next. The caller keeps the source bytes unchanged until it calls
// ggml_backend_cuda_thread_sync_fork() (pinned slice memory or the model's own mapping: both stable), and calls that once per job, before it reports the job done.
// The copy runs on the calling thread's own stream (cudaStreamPerThread), like ggml_backend_cuda_buffer_set_tensor.
// Fork: copy n equal slices device-to-device in ONE kernel launch. The expert-copy callback keeps the experts of a streamed layer in the cache by copying every
// wanted slice from the staged tensor into its cache block: one cudaMemcpyAsync per expert and tensor, hundreds per layer (GLM at 12k tokens: about 2000 D2D copies
// in one prompt pass). Each copy is a driver call; all of them together are a few hundred microseconds of device time. Here the pointer lists go over once and a
// single kernel (one block per slice, 16-byte accesses) does the lot. Returns false when the sizes or addresses are not 16-byte aligned: the caller copies one by one.
static __global__ void k_copy_slices_fork(const char * const * srcs, char * const * dsts, size_t n16) {
    const uint4 * s = (const uint4 *) srcs[blockIdx.x];
    uint4       * d = (uint4 *) dsts[blockIdx.x];
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) {
        d[i] = s[i];
    }
}
// fork: NVTX ranges for the scheduler thread (GGML_NVTX=1 in ggml-backend.cpp): Nsight Systems draws them on the host thread next to the CUDA calls and kernels they launched,
// on the same clock, so a long wait shows up with the name the scheduler gave it. Reached through the proc address, no shared header.
static void ggml_backend_cuda_nvtx_push_fork(const char * name) { nvtxRangePushA(name); }
static void ggml_backend_cuda_nvtx_pop_fork() { nvtxRangePop(); }

static bool ggml_backend_cuda_copy_slices_fork(ggml_backend_t backend, const void * const * srcs, void * const * dsts, size_t n, size_t bytes) {
    if (n == 0) { return true; }
    if (bytes % 16 != 0) { return false; }
    for (size_t i = 0; i < n; ++i) {
        if (((uintptr_t) srcs[i] | (uintptr_t) dsts[i]) % 16 != 0) { return false; }
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_pool_alloc<const char *> d_src(ctx->pool(), n);
    ggml_cuda_pool_alloc<char *>       d_dst(ctx->pool(), n);
    CUDA_CHECK(cudaMemcpyAsync(d_src.ptr, srcs, n*sizeof(void *), cudaMemcpyHostToDevice, ctx->stream()));   // pageable host arrays: staged by the driver before the call returns
    CUDA_CHECK(cudaMemcpyAsync(d_dst.ptr, dsts, n*sizeof(void *), cudaMemcpyHostToDevice, ctx->stream()));
    k_copy_slices_fork<<<(unsigned) n, 256, 0, ctx->stream()>>>(d_src.ptr, d_dst.ptr, bytes/16);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// fork (pool v2, user 2026-11-22): one launch carries out what the heap decided for a new allocation: each move copies an expert (any size) to its new place in
// the pool and then points the expert table at it; a move of 0 bytes only writes the table (an evicted victim goes to the miss entry). Kernels later on the
// stream see the new table, nothing waits on the host. The heap's decision stays on the host (its copy of the map): graph tensor addresses are host pointers.
struct pool_move_fork { const char * src; char * dst; size_t bytes; int32_t * tbl; int32_t idx; int32_t val; };
static __global__ void k_pool_move_fork(const pool_move_fork * mv) {
    const pool_move_fork m = mv[blockIdx.x];
    if (((uintptr_t) m.src | (uintptr_t) m.dst | m.bytes) % 16 == 0) {
        for (size_t i = threadIdx.x; i < m.bytes/16; i += blockDim.x) { ((uint4 *) m.dst)[i] = ((const uint4 *) m.src)[i]; }
    } else {
        for (size_t i = threadIdx.x; i < m.bytes; i += blockDim.x) { m.dst[i] = m.src[i]; }
    }
    __syncthreads();
    if (threadIdx.x == 0 && m.tbl) { m.tbl[m.idx] = m.val; }
}
static bool ggml_backend_cuda_pool_move_fork(ggml_backend_t backend, const pool_move_fork * mv, size_t n) {
    if (n == 0) { return true; }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_pool_alloc<pool_move_fork> d_mv(ctx->pool(), n);
    CUDA_CHECK(cudaMemcpyAsync(d_mv.ptr, mv, n*sizeof(pool_move_fork), cudaMemcpyHostToDevice, ctx->stream()));   // pageable: staged before the call returns
    k_pool_move_fork<<<(unsigned) n, 256, 0, ctx->stream()>>>(d_mv.ptr);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// fork (pool v2 map sync, src/llama-mapsync-fork.h): the host appends changed expert-table entries to a ring in mapped pinned memory; this kernel applies
// [tail, head) on the card's stream and writes the new tail back, no copy call. Entries are applied in ring order: chunks of 256 one after the other, and
// inside a chunk an entry is skipped when a later one of the chunk writes the same (table, index): the last write wins as the host made them.
struct mapsync_entry_fork { uint32_t tbl; int32_t idx; int32_t val; uint32_t pad; };
// h: the host's head when the launch was queued (by value): a kernel that read it when it ran applied the entries of graphs queued after it (GLM 3.5 NaN)
static __global__ void k_mapsync_apply_fork(const mapsync_entry_fork * ring, unsigned long long h, volatile unsigned long long * tail,
                                            unsigned long long cap, int32_t * const * tables) {
    __shared__ uint64_t key[256];
    const unsigned long long t0 = *tail;
    for (unsigned long long c = t0; c < h; c += 256) {
        const unsigned long long i = c + threadIdx.x;
        mapsync_entry_fork m = {};
        const bool have = i < h;
        if (have) { m = ring[i % cap]; }
        key[threadIdx.x] = have ? ((uint64_t) m.tbl << 32 | (uint32_t) m.idx) : ~0ull;
        __syncthreads();
        bool last = have;
        for (unsigned j = threadIdx.x + 1; last && j < 256; ++j) { last = key[j] != key[threadIdx.x]; }
        if (last) { tables[m.tbl][m.idx] = m.val; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { __threadfence_system(); *tail = h; }
}
static void ggml_backend_cuda_mapsync_apply_fork(ggml_backend_t backend, const void * ring, uint64_t head, void * tail, uint64_t cap, int32_t * const * tables_dev) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    k_mapsync_apply_fork<<<1, 256, 0, ctx->stream()>>>((const mapsync_entry_fork *) ring, (unsigned long long) head, (volatile unsigned long long *) tail,
            (unsigned long long) cap, tables_dev);
    CUDA_CHECK(cudaGetLastError());
}
// mapped pinned host memory for the ring: *dev gets the address the kernel uses
static void * ggml_backend_cuda_mapped_alloc_fork(size_t bytes, void ** dev) {
    void * p = nullptr;
    if (ggml_cuda_host_alloc_mapped_fork(&p, bytes, nullptr) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    memset(p, 0, bytes);
    if (cudaHostGetDevicePointer(dev, p, 0) != cudaSuccess) { (void) cudaGetLastError(); cudaFreeHost(p); return nullptr; }
    return p;
}

// fork: pool map alloc (poolmap-fork.cu): alloc + byte moves + table writes on the stream; the report lands in mapped memory (res_host->done set last)
#include "../../../src/llama-poolmap-fork.h"
void ggml_cuda_poolmap_alloc_fork(cudaStream_t st, pm_entry * v, uint32_t * cnt, uint32_t cap, uint64_t lo, uint64_t hi, uint64_t n, uint64_t a,
                                  int32_t id, int64_t hot, int pin, int kind, pm_result * res_dev, char * base, int32_t * const * tables, int32_t E);
static void ggml_backend_cuda_poolmap_alloc_fork(ggml_backend_t backend, pm_entry * v, uint32_t * cnt, uint32_t cap, uint64_t lo, uint64_t hi, uint64_t n, uint64_t a,
                                                 int32_t id, int64_t hot, int pin, int kind, pm_result * res_dev, char * base, int32_t * const * tables, int32_t E) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_poolmap_alloc_fork(ctx->stream(), v, cnt, cap, lo, hi, n, a, id, hot, pin, kind, res_dev, base, tables, E);
}
void ggml_cuda_poolmap_alloc_batch_fork(cudaStream_t st, pm_entry * v, uint32_t * cnt, uint32_t cap, uint64_t lo, uint64_t hi, const pm_req * rq_dev, uint32_t n_rq,
                                        pm_result * res_dev, char * base, int32_t * const * tables, int32_t E, cudaStream_t st_apply, cudaEvent_t ev, void * scratch, pm_batch bt);
static __global__ void k_pm_send_fork(const uint4 * src, uint4 * dst, size_t n16, const char * st, char * dt, size_t tail) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x) { dst[i] = src[i]; }
    if (blockIdx.x == 0 && threadIdx.x < tail) { dt[threadIdx.x] = st[threadIdx.x]; }
}
static cudaStream_t g_pm_st_fork[GGML_CUDA_MAX_DEVICES] = {};
static cudaEvent_t g_pm_ev_fork[GGML_CUDA_MAX_DEVICES] = {};
static cudaStream_t ggml_cuda_poolmap_stream_fork(int device) {
    if (!g_pm_st_fork[device]) {
        int lo = 0, hi = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));   // highest: its one block is next on an SM when a prompt kernel's blocks retire
        CUDA_CHECK(cudaStreamCreateWithPriority(&g_pm_st_fork[device], cudaStreamNonBlocking, hi));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_pm_ev_fork[device], cudaEventDisableTiming));
    }
    return g_pm_st_fork[device];
}
// a list of allocs (sizes may differ) in one launch; requests and reports in mapped memory, each report's done set last: the host goes on and reads them later
static void ggml_backend_cuda_poolmap_alloc_batch_fork(ggml_backend_t backend, pm_entry * v, uint32_t * cnt, uint32_t cap, uint64_t lo, uint64_t hi, const pm_req * rq_dev,
                                                       uint32_t n_rq, pm_result * res_dev, char * base, int32_t * const * tables, int32_t E, pm_batch bt) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    // user 2026-11-22: the alloc runs on its own stream, not behind the ring's queued uploads; the ring waits for its moves on an event, the host for no upload
    cudaStream_t st = ggml_cuda_poolmap_stream_fork(ctx->device);
    // the alloc only: the applies (moves, table writes) go on the ring through ggml_backend_cuda_poolmap_apply_fork once the host knows from the reports
    // which compute they wait for (a freed expert's layer may still run: its table entry turned -1 under its kernels gave NaN at token 0)
    ggml_cuda_poolmap_alloc_batch_fork(st, v, cnt, cap, lo, hi, rq_dev, n_rq, res_dev, base, tables, E, nullptr, g_pm_ev_fork[ctx->device], (char *) cnt + 256, bt);   // the map buffer's scratch (pm_scratch_bytes): the size-class lists
}
void ggml_cuda_poolmap_apply_fork(cudaStream_t st, cudaEvent_t ev, const pm_mv * ops_dev, uint32_t n_ops, char * base, int32_t * const * tables, int32_t E);
// the last batch's applies on this backend's stream (the ring), behind what the caller queued there and the alloc's event
static void ggml_backend_cuda_poolmap_apply_fork(ggml_backend_t backend, const pm_mv * ops_dev, uint32_t n_ops, char * base, int32_t * const * tables, int32_t E) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_poolmap_apply_fork(ctx->stream(), g_pm_ev_fork[ctx->device], ops_dev, n_ops, base, tables, E);
}
// the map to and from the card (set at start and for --moe map-check=1, a debug read after every alloc): synchronous
static void ggml_backend_cuda_poolmap_io_fork(ggml_backend_t backend, void * dev, void * host, size_t bytes, int to_dev) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    cudaStream_t st = ggml_cuda_poolmap_stream_fork(ctx->device);   // ordered before the next batch on the same stream; a send waits for nothing
    if (!to_dev) {
        CUDA_CHECK(cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        return;
    }
    // a send goes through mapped memory and a kernel, not the copy engine: a cudaMemcpyAsync queues behind the ring's uploads on the same engine
    // (two staging buffers in turn: the one a kernel may still read is not written; each send is followed by its batch on this stream)
    static char * stg[GGML_CUDA_MAX_DEVICES][2] = {}, * stg_dev[GGML_CUDA_MAX_DEVICES][2] = {};
    static size_t stg_n[GGML_CUDA_MAX_DEVICES][2] = {};
    static cudaEvent_t stg_ev[GGML_CUDA_MAX_DEVICES][2] = {};
    static int turn[GGML_CUDA_MAX_DEVICES] = {};
    const int d = ctx->device, t = turn[d]; turn[d] ^= 1;
    if (stg_ev[d][t]) { CUDA_CHECK(cudaEventSynchronize(stg_ev[d][t])); } else { CUDA_CHECK(cudaEventCreateWithFlags(&stg_ev[d][t], cudaEventDisableTiming)); }
    const size_t need = (bytes + 15) / 16 * 16;
    if (stg_n[d][t] < need) {
        if (stg[d][t]) { CUDA_CHECK(cudaFreeHost(stg[d][t])); }
        stg_n[d][t] = std::max<size_t>(need, 4u << 20);
        CUDA_CHECK(ggml_cuda_host_alloc_mapped_fork((void **) &stg[d][t], stg_n[d][t], nullptr));
        CUDA_CHECK(cudaHostGetDevicePointer((void **) &stg_dev[d][t], stg[d][t], 0));
    }
    memcpy(stg[d][t], host, bytes);
    const size_t n16 = bytes / 16, tail = bytes - n16 * 16;
    k_pm_send_fork<<<(unsigned) std::min<size_t>(64, (n16 + 255) / 256 + 1), 256, 0, st>>>((const uint4 *) stg_dev[d][t], (uint4 *) dev, n16, (const char *) stg_dev[d][t] + n16 * 16, (char *) dev + n16 * 16, tail);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stg_ev[d][t], st));
}

extern int ggml_cuda_fattn_force_fork;   // fattn.cu
static void ggml_backend_cuda_fattn_force_set_fork(int kernel) { ggml_cuda_fattn_force_fork = kernel; }
extern bool ggml_cuda_fattn_rows_fork;   // fattn.cu
static void ggml_backend_cuda_fattn_rows_set_fork(int on) { ggml_cuda_fattn_rows_fork = on != 0; }
extern int ggml_cuda_fattn_mma_quant_fork;   // fattn.cu: --moe fattn-mma-quant=0, quantized K/V go through an f16 copy again
static void ggml_backend_cuda_fattn_mma_quant_set_fork(int on) { ggml_cuda_fattn_mma_quant_fork = on != 0; }
extern int ggml_cuda_fattn_kq_i8_fork;   // fattn.cu: --moe fattn-kq-i8=1, Q·K on int8 tensor cores (q8_0 / q4_0 K)
static void ggml_backend_cuda_fattn_kq_i8_set_fork(int on) { ggml_cuda_fattn_kq_i8_fork = on != 0; }
extern int ggml_cuda_fattn_kq_i4_fork;   // fattn.cu: --moe fattn-kq-i4=1, Q·K on s4 tensor cores (q4_0 / tbq3_0 K)
static void ggml_backend_cuda_fattn_kq_i4_set_fork(int on) { ggml_cuda_fattn_kq_i4_fork = on != 0; }
extern int ggml_cuda_fattn_kq_f8_fork;   // fattn.cu: --moe fattn-kq-f8=1, Q·K on e4m3 tensor cores (f8_e4m3 K, sm_89+)
static void ggml_backend_cuda_fattn_kq_f8_set_fork(int on) { ggml_cuda_fattn_kq_f8_fork = on != 0; }

static void ggml_backend_cuda_set_tensor_nosync_fork(ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buf->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_link_use * lu = ggml_cuda_h2d_pace(cudaStreamPerThread, ctx->device, size);
    ggml_cuda_dma(cudaStreamPerThread, ctx->device, (char *) tensor->data + offset, size, tensor->name, [&] {
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    });
    ggml_cuda_link_end(cudaStreamPerThread, lu);
}
static void ggml_backend_cuda_thread_sync_fork() {
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// fork (hook ggml_backend_fork_event_query_fork; the RAM pool's async readers, ggml-rampool-fork.cpp ggml_rampool_async_reap_fork): whether the event's work
// has passed, without waiting
static bool ggml_backend_cuda_event_query_fork(ggml_backend_event_t event) {
    const cudaError_t q = cudaEventQuery((cudaEvent_t) event->context);
    if (q == cudaErrorNotReady) { (void) cudaGetLastError(); return false; }
    CUDA_CHECK(q);
    return true;
}

// fork (hook ggml_backend_fork_standing_fork, ggml_backend_sched_standing_fork): what of this card has not passed, into the log: the blocks between the cards by their read and write halves,
// then its streams. The thread that queues may stand inside a copy and hold the blocks' lock: read without it. The streams last: a query may wait for a driver lock that thread holds
static void ggml_backend_cuda_standing_fork(ggml_backend_t backend) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    const auto open = [](cudaEvent_t e) { return e != nullptr && cudaEventQuery(e) == cudaErrorNotReady; };
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        const ggml_cuda_xstage_ring & R = g_xstage[ctx->device][d];
        for (int i = 0; i < GGML_CUDA_XSTAGE_N_SMALL + GGML_CUDA_XSTAGE_N_BIG; i++) {
            const ggml_cuda_xstage_block & e = i < GGML_CUDA_XSTAGE_N_SMALL ? R.small[i] : R.big[i - GGML_CUDA_XSTAGE_N_SMALL];
            const bool rd = open(e.d2h_done), wr = open(e.h2d_done);
            if (!rd && !wr && !e.early) { continue; }
            GGML_LOG_WARN("standing: CUDA%d -> CUDA%d block %d of %.1f MiB%s%s: read half %s, write half %s\n", ctx->device, d, i, e.cap / 1048576.0, e.early ? ", sent ahead: " : "",
                          e.early ? e.early->name : "", rd ? "waits" : "done", wr ? "waits" : "done");
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_STREAMS; i++) {
        const cudaStream_t st = ctx->streams[ctx->device][i];
        if (st && cudaStreamQuery(st) == cudaErrorNotReady) { GGML_LOG_WARN("standing: CUDA%d stream %d holds work\n", ctx->device, i); }
    }
    (void) cudaGetLastError();
}

// fork: the cuBLAS handles (each with its workspace) of every stream a graph's parallel branches run on, made before the MoE pool reads the free VRAM: streams 0..3
// (ggml_backend_cuda_graph_optimize fans out to 3 branches). Made in the first prompt pass instead, they found the pool's ~95 MiB margin gone: "the resource allocation
// failed ... cublasCreate_v2" (Qwen3.8 IQ3_S, 2 x 3090, 2026-11-12). shortcut: 3 is that function's max_fan_out, raise both together.
void ggml_backend_cuda_fa_lists_fork(unsigned long long * out);   // fattn.cu
static void ggml_backend_cuda_warm_cublas_fork(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) { return; }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    const int saved = ctx->curr_stream_no;
    for (int s = 0; s <= 3; ++s) { ctx->curr_stream_no = s; (void) ctx->cublas_handle(); }
    ctx->curr_stream_no = saved;
}

static uint64_t ggml_backend_cuda_h2d_bytes(ggml_backend_dev_t dev) {   // fork: see g_h2d_bytes_fork
    return g_h2d_bytes_fork[((ggml_backend_cuda_device_context *) dev->context)->device].load(std::memory_order_relaxed);
}

// void * (*)(ggml_backend_dev_t dev, size_t size): the bell of a layer whose cache is on dev
static void * ggml_backend_cuda_bell_alloc_fork(ggml_backend_dev_t dev, size_t size) {
    return ggml_cuda_bell_alloc(((ggml_backend_cuda_device_context *) dev->context)->device, size);
}

void ggml_cuda_mmvq_tune_fork(int device, const ggml_tensor * w);   // mmvq.cu
static void ggml_backend_cuda_mmvq_tune_fork(const ggml_tensor * w) {
    if (w && w->buffer && w->data && ggml_backend_buft_is_cuda(w->buffer->buft)) {
        ggml_cuda_mmvq_tune_fork(((ggml_backend_cuda_buffer_type_context *) w->buffer->buft->context)->device, w);
    }
}

// fork: the expert kernels read a view whose nb[2] is a unit smaller than an expert, with unit offsets as ids: MMVQ steps by nb[2] / block bytes, and for
// several tokens MMQ and the sorted path take the logical ids and the table (GGML_FORK_MMID_SRC_TABLE, GGML_FORK_MMID_SRC_AUX) and size their grid by the table's experts, not by ne[2]
// (test-backend-ops MUL_MAT_ID unit cases). The expert pool may then use unit views (--moe pool-v2, fork/docs/pool-v2.md); float experts keep block views (mmf)
static bool ggml_backend_cuda_unit_views_fork(void) {
    return true;
}

// fork: the query tokens from which the flash attention leaves out the masked cells of its own pass (scan_mask in fattn-common.cu: Q->ne[1] >= 1024, keep the two
// equal). For the pass planner's price: measured 2026-12-26 on an empty context, 1024 queries read 0.72-0.75 of the cells up to the pass's end, 8192 read 0.53, 512 all
static int ggml_backend_cuda_att_skip_fork(void) {
    return 1024;
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    // fork: the core asks for hooks by the neutral name ggml_backend_fork_<x> (src/llama-backend-fork.h); here they are the ggml_backend_cuda_<x> functions
    if (strncmp(name, "ggml_backend_fork_", 18) == 0) {
        const std::string cuda_name = std::string("ggml_backend_cuda_") + (name + 18);
        return ggml_backend_cuda_reg_get_proc_address(reg, cuda_name.c_str());
    }
    if (strcmp(name, "ggml_backend_cuda_mmvq_tune") == 0) {   // fork: (const ggml_tensor *) the one-token matvec block height for this weight, timed (mmvq.cu)
        return (void *) ggml_backend_cuda_mmvq_tune_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_group_matvecs_fork") == 0) {   // fork: void (ggml_backend_t, ggml_cgraph *) matvecs of one input side by side, for one launch (fusion.cu)
        return (void *) ggml_backend_cuda_group_matvecs_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_keep_sums_fork") == 0) {   // fork: void (ggml_cgraph *, keep, void *) what the experts' weighted sum reads, and until which node (fusion.cu)
        return (void *) ggml_cuda_keep_sums_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_fa_lists_fork") == 0) {   // fork: void (unsigned long long [2]) the cells and count of the 8-query sparse lists (fattn.cu)
        return (void *) ggml_backend_cuda_fa_lists_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_offload_min_fork") == 0) {   // fork, asked as ggml_backend_fork_offload_min_fork: void (int) from how many rows on a product with a weight in RAM is computed on a card
        return (void *) ggml_backend_cuda_offload_min_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_h2d_bytes") == 0) {
        return (void *)ggml_backend_cuda_h2d_bytes;
    }
    if (strcmp(name, "ggml_backend_kernel_counts_fork") == 0) {   // fork: size_t (char * buf, size_t len, int slot), ggml-kernel-counts-fork.h
        return (void *) ggml_backend_cuda_kernel_counts_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_warm_cublas_fork") == 0) {
        return (void *)ggml_backend_cuda_warm_cublas_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_last_oom_fork") == 0) {
        return (void *)ggml_backend_cuda_last_oom_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_graph_counts_fork") == 0) {   // fork: void (int device, uint64_t * wait, uint64_t * asks, uint64_t * recs)
        return (void *)ggml_backend_cuda_graph_counts_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_graph_place_set_fork") == 0) {   // fork: void (int on)
        return (void *)ggml_backend_cuda_graph_place_set_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_device_wait_fork") == 0) {
        return (void *)ggml_backend_cuda_device_wait_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_pieces_fork") == 0) {
        return (void *)ggml_backend_cuda_pieces_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_room_buffer_fork") == 0) {
        return (void *)ggml_backend_cuda_room_buffer_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_kernels_bytes_fork") == 0) {
        return (void *)ggml_backend_cuda_kernels_bytes_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_kernels_bytes_set_fork") == 0) {
        return (void *)ggml_backend_cuda_kernels_bytes_set_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_no_recording_fork") == 0) {
        return (void *)ggml_backend_cuda_no_recording_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_unit_views_fork") == 0) {
        return (void *)ggml_backend_cuda_unit_views_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_att_skip_fork") == 0) {
        return (void *)ggml_backend_cuda_att_skip_fork;
    }
#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)   // its definition's guard: the deferred pins exist on Linux CUDA only (the caller reads none)
    if (strcmp(name, "ggml_backend_cuda_pins_stay_fork") == 0) {
        return (void *)ggml_backend_cuda_pins_stay_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_pins_pending_fork") == 0) {
        return (void *)ggml_backend_cuda_pins_pending_fork;
    }
#endif
    if (strcmp(name, "ggml_backend_cuda_graphs_trim_on_fork") == 0) {
        return (void *)ggml_backend_cuda_graphs_trim_on_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_set_room_fork") == 0) {
        return (void *)ggml_backend_cuda_set_room_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_event_query_fork") == 0) {   // asked as ggml_backend_fork_event_query_fork (ggml-rampool-fork.cpp rp_ev_query): the prefix rewrite above maps it here; the neutral name itself never reaches this table (bug-log 44)
        return (void *)ggml_backend_cuda_event_query_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_standing_fork") == 0) {
        return (void *)ggml_backend_cuda_standing_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_nvtx_push_fork") == 0) {
        return (void *)ggml_backend_cuda_nvtx_push_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_nvtx_pop_fork") == 0) {
        return (void *)ggml_backend_cuda_nvtx_pop_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_copy_slices_fork") == 0) {
        return (void *)ggml_backend_cuda_copy_slices_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_pool_move_fork") == 0) {
        return (void *)ggml_backend_cuda_pool_move_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_mapsync_apply_fork") == 0) {
        return (void *)ggml_backend_cuda_mapsync_apply_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_mapped_alloc_fork") == 0) {
        return (void *)ggml_backend_cuda_mapped_alloc_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_poolmap_alloc_fork") == 0) {
        return (void *)ggml_backend_cuda_poolmap_alloc_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_poolmap_alloc_batch_fork") == 0) {
        return (void *)ggml_backend_cuda_poolmap_alloc_batch_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_poolmap_apply_fork") == 0) {
        return (void *)ggml_backend_cuda_poolmap_apply_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_poolmap_io_fork") == 0) {
        return (void *)ggml_backend_cuda_poolmap_io_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_obs_prompt_init_fork") == 0) {
        return (void *)ggml_backend_cuda_obs_prompt_init_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_obs_prompt_read_fork") == 0) {
        return (void *)ggml_backend_cuda_obs_prompt_read_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_fattn_rows_fork") == 0) {
        return (void *) ggml_backend_cuda_fattn_rows_set_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_fattn_kq_i8_fork") == 0) {
        return (void *) ggml_backend_cuda_fattn_kq_i8_set_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_fattn_kq_i4_fork") == 0) {
        return (void *) ggml_backend_cuda_fattn_kq_i4_set_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_fattn_kq_f8_fork") == 0) {
        return (void *) ggml_backend_cuda_fattn_kq_f8_set_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_fattn_mma_quant_fork") == 0) {
        return (void *) ggml_backend_cuda_fattn_mma_quant_set_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_fattn_force_fork") == 0) {
        return (void *)ggml_backend_cuda_fattn_force_set_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_set_tensor_nosync_fork") == 0) {
        return (void *)ggml_backend_cuda_set_tensor_nosync_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_thread_sync_fork") == 0) {
        return (void *)ggml_backend_cuda_thread_sync_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_obs_trace_init_fork") == 0) {
        return (void *)ggml_backend_cuda_obs_trace_init_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_obs_trace_read_fork") == 0) {
        return (void *)ggml_backend_cuda_obs_trace_read_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_obs_full_off_fork") == 0) {
        return (void *)ggml_backend_cuda_obs_full_off_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_obs_full_init_fork") == 0) {
        return (void *)ggml_backend_cuda_obs_full_init_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_obs_full_read_fork") == 0) {
        return (void *)ggml_backend_cuda_obs_full_read_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_obs_enable") == 0) {
        return (void *)ggml_backend_cuda_obs_enable;
    }
    if (strcmp(name, "ggml_backend_cuda_obs_read") == 0) {
        return (void *)ggml_backend_cuda_obs_read;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
#ifdef USE_CUDA_GRAPH
    if (strcmp(name, "ggml_backend_comm_graphs_fork") == 0) {
        return (void *)ggml_backend_cuda_comm_graphs_fork;
    }
    if (strcmp(name, "ggml_backend_comm_graphs_between_fork") == 0) {
        return (void *)ggml_backend_cuda_comm_graphs_between_fork;
    }
#endif
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_cuda_host_cache") == 0) {
        return (void *)ggml_backend_cuda_host_cache;
    }
    if (strcmp(name, "ggml_backend_cuda_set_graph_hook_fork") == 0) {
        return (void *) ggml_backend_cuda_set_graph_hook_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_scratch_fork") == 0) {
        return (void *)ggml_backend_cuda_scratch_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_node_scratch_fork") == 0) {   // fork: the scratch a node takes, before it runs
        return (void *)ggml_backend_cuda_node_scratch_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_nodes_scratch_fork") == 0) {  // fork: the most scratch any of a split's nodes takes (one device switch)
        return (void *)ggml_backend_cuda_nodes_scratch_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_copy_scratch_fork") == 0) {   // fork: the scratch a cross-card input copy takes on its source card
        return (void *)ggml_backend_cuda_copy_scratch_fork;
    }
    if (strcmp(name, "ggml_backend_cuda_driver_version_fork") == 0) {   // fork: part of the key of the VRAM need the engine stores (where /proc has no driver)
        return (void *)ggml_backend_cuda_driver_version_fork;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (strcmp(name, "ggml_backend_cuda_pin_defer") == 0) {   // fork: the loader's host weights pinned after its reads (llama-model.cpp)
        return (void *)ggml_backend_cuda_pin_defer;
    }
    if (strcmp(name, "ggml_backend_cuda_pin_deferred_one") == 0) {   // fork: one of them as soon as its last read lands (llama-model-loader.cpp)
        return (void *)ggml_backend_cuda_pin_deferred_one;
    }
#endif
    if (strcmp(name, "ggml_backend_cuda_pin_range_fork") == 0) {   // fork: the RAM pool pins its chunks after the fill (llama-moecache-fork.cpp, rp_pin_raw)
        return (void *)ggml_backend_cuda_pin_range_fork;
    }
    if (strcmp(name, "ggml_backend_bell_alloc") == 0) {   // fork: the decode bell's memory, read and written by its card by pointer (moe-bell.cu)
        return (void *)ggml_backend_cuda_bell_alloc_fork;
    }
    if (strcmp(name, "ggml_backend_bell_free") == 0) {
        return (void *)ggml_cuda_bell_free;
    }
    if (strcmp(name, "ggml_backend_cuda_unpin_range_fork") == 0) {
        return (void *)ggml_backend_cuda_unpin_range_fork;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    {   // fork: the main stream above the others, so a side-stream kernel of the two-stream decode plan (ggml-streams-fork.h) takes only the SMs the main
        // chain leaves free: blocks are handed out by priority, without it a big matvec on either stream holds every SM until its last wave (trace
        // 2026-11-19). Made here, before anything asks the context for it (here, not in common.cuh: a header edit rebuilds every CUDA file).
        // GGML_CUDA_STREAMS_PRIO=0: all streams at the default priority
        static const bool prio = !getenv("GGML_CUDA_STREAMS_PRIO") || atoi(getenv("GGML_CUDA_STREAMS_PRIO")) != 0;
        int least = 0, greatest = 0;
        if (prio && ctx->streams[device][0] == nullptr && cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess && greatest < least) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithPriority(&ctx->streams[device][0], cudaStreamNonBlocking, greatest));
        }
    }
#endif
#ifdef USE_CUDA_GRAPH
    if (ggml_cuda_streams_fork() > 0) {
        // fork: the launches of a planned graph are joined at every chunk's end, and the plan takes graphs whose nodes are all within 4 MiB: over two
        // chunks no buffer of such a graph goes to a second node, so only launches that need each other's results wait (ggml-alloc.c)
        ggml_gallocr_set_spread_fork(2 * ggml_cuda_graph_chunk_size(), (size_t) 4 << 20, false);
    }
#endif
    ggml_backend_sched_set_xcopy_ahead(ggml_backend_cuda_xcopy_ahead);
    ggml_backend_sched_set_xcopy_dst_ordered(ggml_backend_cuda_xcopy_dst_ordered);   // fork: see ggml_cuda_xstage_copy
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_backend_sched_set_stamp_fn(ggml_backend_cuda_stamp);                        // fork: see ggml_backend_cuda_stamp
    ggml_backend_sched_set_read_host_fn(ggml_backend_cuda_read_host);                // fork: a graph's inputs do not wait behind the expert uploads
#endif

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
