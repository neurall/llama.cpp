#include "../ggml/src/ggml-sim-fork.h"
#include "llama-fork.h"   // fork API
#include "ggml-backend-fork.h"   // fork API
#include <csignal>
#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "draft-arch-fork.h"

#include "build-info.h"
#include "ca-certs-fork.h"
#include "common.h"
#include "own-folder-fork.h"
#if defined(__APPLE__) && defined(__MACH__)
#include <mach-o/dyld.h>
#include <limits.h>
#endif
#include <mutex>
#include <numeric>
#include "../src/llama-backend-fork.h"
#include "../src/llama-sidefile-fork.h"
#include "../src/llama-densecache-fork.h"
#include "../src/llama-estimate-fork.h"
#include "../src/llama-kvzone-fork.h"   // kvz_grows
#include "../src/llama-passplan-fork.h"   // settled_token_us
#include "../src/llama-place-fork.h"
#include "../src/llama-splitplan-fork.h"   // dsb_matrix_shares: the cards' parts of a cut matrix
#include "../src/llama-featrows-fork.h"   // the default-off features' rows and the planner's bids on them
#include "../src/llama-hostroom-fork.h"
#include "cpu-topo-fork.h"
#include "moe-place-fork.h"

#include "../src/llama-ext.h"

#include "fit.h"
#include "fit-retry-fork.h"
#include "log.h"
#include "llama.h"
#include "llama-fork-hooks.h"   // fork: llama_arch_layer_major_fork
#include "sampling.h"
#include "speculative.h"
#include "spec-depth-fork.h"
#include "spec-auto-fork.h"
#include "draft-ubatch-fork.h"
#include "spec-mtp-fork.h"
#include "unicode.h"

#include <algorithm>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <cinttypes>
#include <climits>
#include <cmath>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__APPLE__) && defined(__MACH__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <locale>
#include <windows.h>
#include <psapi.h>
#include <string.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#if !defined(_WIN32)
#include <sys/types.h>
#include <pwd.h>
#endif

#if defined(_AIX)
#include <sys/systemcfg.h>
#endif

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

common_time_meas::common_time_meas(int64_t & t_acc, bool disable) : t_start_us(disable ? -1 : ggml_time_us()), t_acc(t_acc) {}

common_time_meas::~common_time_meas() {
    if (t_start_us >= 0) {
        t_acc += ggml_time_us() - t_start_us;
    }
}

//
// CPU utils
//

int32_t common_cpu_get_num_physical_cores() {
#if defined(_AIX)
    int32_t logical_cpus = _system_configuration.ncpus;
    int32_t smt_threads = _system_configuration.smt_threads;
    if (smt_threads > 0) {
        return static_cast<int32_t>(logical_cpus / smt_threads);
    }
    if (logical_cpus > 0) {
        return static_cast<int32_t>(logical_cpus);
    }
#elif defined(__linux__)
    // enumerate the set of thread siblings, num entries is num cores
    std::unordered_set<std::string> siblings;
    for (uint32_t cpu=0; cpu < UINT32_MAX; ++cpu) {
        std::ifstream thread_siblings("/sys/devices/system/cpu/cpu"
            + std::to_string(cpu) + "/topology/thread_siblings");
        if (!thread_siblings.is_open()) {
            break; // no more cpus
        }
        std::string line;
        if (std::getline(thread_siblings, line)) {
            siblings.insert(line);
        }
    }
    if (!siblings.empty()) {
        return static_cast<int32_t>(siblings.size());
    }
#elif defined(__APPLE__) && defined(__MACH__)
    int32_t num_physical_cores;
    size_t len = sizeof(num_physical_cores);
    int result = sysctlbyname("hw.perflevel0.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
    result = sysctlbyname("hw.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
#elif defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    unsigned int n_threads_win = std::thread::hardware_concurrency();
    unsigned int default_threads = n_threads_win > 0 ? (n_threads_win <= 4 ? n_threads_win : n_threads_win / 2) : 4;

    DWORD buffer_size = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_size)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            return default_threads;
        }
    }

    std::vector<char> buffer(buffer_size);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &buffer_size)) {
        return default_threads;
    }

    int32_t num_physical_cores = 0;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    while (buffer_size > 0) {
        if (info->Relationship == RelationProcessorCore) {
            num_physical_cores += info->Processor.GroupCount;
        }
        buffer_size -= info->Size;
        info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(reinterpret_cast<char*>(info) + info->Size);
    }

    return num_physical_cores > 0 ? num_physical_cores : default_threads;
#endif
    unsigned int n_threads = std::thread::hardware_concurrency();
    return n_threads > 0 ? (n_threads <= 4 ? n_threads : n_threads / 2) : 4;
}

#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
#include <pthread.h>

static void cpuid(unsigned leaf, unsigned subleaf,
                  unsigned *eax, unsigned *ebx, unsigned *ecx, unsigned *edx) {
    __asm__("movq\t%%rbx,%%rsi\n\t"
            "cpuid\n\t"
            "xchgq\t%%rbx,%%rsi"
            : "=a"(*eax), "=S"(*ebx), "=c"(*ecx), "=d"(*edx)
            : "0"(leaf), "2"(subleaf));
}

static int pin_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
}

static bool is_hybrid_cpu(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(7, 0, &eax, &ebx, &ecx, &edx);
    return !!(edx & (1u << 15));
}

static bool is_running_on_efficiency_core(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(0x1a, 0, &eax, &ebx, &ecx, &edx);
    int intel_atom = 0x20;
    int core_type = (eax & 0xff000000u) >> 24;
    return core_type == intel_atom;
}

static int cpu_count_math_cpus(int n_cpu) {
    int result = 0;
    for (int cpu = 0; cpu < n_cpu; ++cpu) {
        if (pin_cpu(cpu)) {
            return -1;
        }
        if (is_running_on_efficiency_core()) {
            continue; // efficiency cores harm lockstep threading
        }
        ++cpu; // hyperthreading isn't useful for linear algebra
        ++result;
    }
    return result;
}

#endif // __x86_64__ && __linux__


// CPUs the container may use: its cgroup CPU quota (v2 cpu.max "QUOTA PERIOD", v1 cpu.cfs_quota_us / cpu.cfs_period_us) as quota / period; 0 when there is none.
// A rented container shows all cores of the host (256) but is throttled to its quota (27.3 CPUs on the 5090 box): 127 threads on it were paused for most of every
// 100 ms period, 96 ms per token at a 95% cache hit rate and 1% of the RAM and PCIe bandwidth in use.
static double common_cpu_quota() {
#if defined(__linux__)
    if (FILE * f = fopen("/sys/fs/cgroup/cpu.max", "r")) {
        char q[32] = {}; long period = 0;
        const bool ok = fscanf(f, "%31s %ld", q, &period) == 2;
        fclose(f);
        if (ok && strcmp(q, "max") != 0 && period > 0) { return atof(q) / (double) period; }
        return 0.0;
    }
    long quota = -1, period = 0;
    for (const char * dir : { "/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct" }) {
        FILE * fq = fopen((std::string(dir) + "/cpu.cfs_quota_us").c_str(), "r");
        FILE * fp = fopen((std::string(dir) + "/cpu.cfs_period_us").c_str(), "r");
        const bool ok = fq && fp && fscanf(fq, "%ld", &quota) == 1 && fscanf(fp, "%ld", &period) == 1;
        if (fq) { fclose(fq); }
        if (fp) { fclose(fp); }
        if (ok) { return quota > 0 && period > 0 ? (double) quota / (double) period : 0.0; }
    }
#endif
    return 0.0;
}

static int32_t common_cpu_get_num_math_raw();

int32_t common_cpu_get_num_math() {
    const int32_t n = common_cpu_get_num_math_raw();
    const double  q = common_cpu_quota();
    if (q > 0.0 && (int32_t) q < n) {
        char v[16], w[120];
        snprintf(v, sizeof v, "%d", std::max(1, (int32_t) q));
        snprintf(w, sizeof w, "container CPU quota %.1f cpus < %d cores seen: threads follow the quota", q, n);
        llama_moe_decision_fork("threads", v, w);
        return std::max(1, (int32_t) q);
    }
    return n;
}

/**
 * Returns number of CPUs on system that are useful for math.
 */
static int32_t common_cpu_get_num_math_raw() {
#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
    int n_cpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_cpu < 1) {
        return common_cpu_get_num_physical_cores();
    }
    if (is_hybrid_cpu()) {
        cpu_set_t affinity;
        if (!pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity)) {
            int result = cpu_count_math_cpus(n_cpu);
            pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity);
            if (result > 0) {
                return result;
            }
        }
    }
#elif defined(__riscv) && defined(__linux__)
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    int32_t n_a100 = 0;
    while (std::getline(cpuinfo, line)) {
        std::istringstream fields(line);
        std::string key;
        std::string separator;
        uint64_t marchid;
        if (fields >> key >> separator >> std::hex >> marchid &&
            key == "marchid" && separator == ":" && marchid == UINT64_C(0x8000000041000002)) {
            ++n_a100;
        }
    }
    if (n_a100 > 0) {
        return n_a100;
    }
#elif defined(__powerpc64__) || defined(__powerpc__)
    int32_t smt_factor = 1;
    int phy_cpus = common_cpu_get_num_physical_cores();
    int logical_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (phy_cpus > 0 && logical_cpus > phy_cpus) {
        smt_factor = logical_cpus / phy_cpus;
    }
    return phy_cpus * std::min(smt_factor, 2);
#endif
    return common_cpu_get_num_physical_cores();
}

// Helper for setting process priority

#if defined(_WIN32)

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    DWORD p = NORMAL_PRIORITY_CLASS;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = BELOW_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_NORMAL:   p = NORMAL_PRIORITY_CLASS;       break;
        case GGML_SCHED_PRIO_MEDIUM:   p = ABOVE_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_HIGH:     p = HIGH_PRIORITY_CLASS;         break;
        case GGML_SCHED_PRIO_REALTIME: p = REALTIME_PRIORITY_CLASS;     break;
    }

    if (!SetPriorityClass(GetCurrentProcess(), p)) {
        COM_WRN("failed to set process priority class %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#else // MacOS and POSIX
#include <sys/types.h>
#include <sys/resource.h>

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    int p = 0;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p =  5;  break;
        case GGML_SCHED_PRIO_NORMAL:   p =  0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   p = -5;  break;
        case GGML_SCHED_PRIO_HIGH:     p = -10; break;
        case GGML_SCHED_PRIO_REALTIME: p = -20; break;
    }

    if (setpriority(PRIO_PROCESS, 0, p) != 0) {
        COM_WRN("failed to set process priority %d : %s (%d)\n", prio, strerror(errno), errno);
        return false;
    }
    return true;
}

#endif

//
// CLI argument parsing
//


void postprocess_cpu_params(common_cpu_params & cpuparams, const common_cpu_params * role_model) {
    int32_t n_set = 0;

    if (cpuparams.n_threads < 0) {
        // Assuming everything about cpuparams is invalid
        if (role_model != nullptr) {
            cpuparams = *role_model;
        } else {
            cpuparams.n_threads = common_cpu_get_num_math();
            cpuparams.auto_threads = true;
        }
    }

    for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (cpuparams.cpumask[i]) {
            n_set++;
        }
    }

    if (n_set && n_set < cpuparams.n_threads) {
        // Not enough set bits, may experience performance issues.
        COM_WRN("Not enough set bits in CPU mask (%d) to satisfy requested thread count: %d\n", n_set, cpuparams.n_threads);
    }
}

bool parse_cpu_range(const std::string & range, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    size_t dash_loc = range.find('-');
    if (dash_loc == std::string::npos) {
        COM_ERR("%s", "Format of CPU range is invalid! Expected [<start>]-[<end>].\n");
        return false;
    }

    size_t start_i;
    size_t end_i;

    if (dash_loc == 0) {
        start_i = 0;
    } else {
        start_i = std::stoull(range.substr(0, dash_loc));
        if (start_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "Start index out of bounds!\n");
            return false;
        }
    }

    if (dash_loc == range.length() - 1) {
        end_i = GGML_MAX_N_THREADS - 1;
    } else {
        end_i = std::stoull(range.substr(dash_loc + 1));
        if (end_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "End index out of bounds!\n");
            return false;
        }
    }

    for (size_t i = start_i; i <= end_i; i++) {
        boolmask[i] = true;
    }

    return true;
}

bool parse_cpu_mask(const std::string & mask, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    // Discard potential 0x prefix
    size_t start_i = 0;
    if (mask.length() >= 2 && mask.substr(0, 2) == "0x") {
        start_i = 2;
    }

    size_t num_digits = mask.length() - start_i;
    num_digits = std::min<size_t>(num_digits, 128);

    size_t end_i = num_digits + start_i;

    for (size_t i = start_i, n = (num_digits*4 - 1); i < end_i; i++, n-=4) {
        char c = mask.at(i);
        int8_t id = c;

        if ((c >= '0' && c <= '9')) {
            id -= '0';
        } else if (c >= 'a' && c <= 'f') {
            id -= 'a' - 10;
        } else if (c >= 'A' && c <= 'F') {
            id -= 'A' - 10;
        } else {
            COM_ERR("Invalid hex character '%c' at position %d\n", c, int32_t(i));
            return false;
        }

        boolmask[  n  ] = boolmask[  n  ] || ((id & 8) != 0);
        boolmask[n - 1] = boolmask[n - 1] || ((id & 4) != 0);
        boolmask[n - 2] = boolmask[n - 2] || ((id & 2) != 0);
        boolmask[n - 3] = boolmask[n - 3] || ((id & 1) != 0);
    }

    return true;
}

#if defined(_WIN32)
// fork: Windows deaths that left no line (the 8 GB laptop Ergo r1j_w10: 0xc0000409 in ucrtbase.dll at the first decode, nothing in the log): the CRT's invalid
// parameter check, abort(), and any unhandled exception now say what and where on stderr before the process ends
static void fork_win_invalid_param(const wchar_t * expr, const wchar_t * func, const wchar_t * file, unsigned line, uintptr_t) {
    fprintf(stderr, "\nFATAL: CRT invalid parameter: %ls in %ls (%ls:%u)\n", expr ? expr : L"?", func ? func : L"?", file ? file : L"?", line);
    fflush(stderr);
    TerminateProcess(GetCurrentProcess(), 3);   // not _exit: its DLL detach can hang on a CUDA thread (r1x_w10 sat alive after FATAL)
}
static void fork_win_sigabrt(int) {
    fprintf(stderr, "\nFATAL: abort() called\n");
    fflush(stderr);
    TerminateProcess(GetCurrentProcess(), 3);
}
static LONG WINAPI fork_win_seh(EXCEPTION_POINTERS * ep) {
    HMODULE mod = nullptr;
    char name[MAX_PATH] = "?";
    const void * addr = ep->ExceptionRecord->ExceptionAddress;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR) addr, &mod)) { GetModuleFileNameA(mod, name, MAX_PATH); }
    fprintf(stderr, "\nFATAL: exception 0x%08lx at %p (%s+0x%llx)\n", (unsigned long) ep->ExceptionRecord->ExceptionCode, addr, name,
            (unsigned long long) ((const char *) addr - (const char *) mod));
    const EXCEPTION_RECORD * er = ep->ExceptionRecord;
    if (er->ExceptionCode == 0xE06D7363 && er->NumberParameters >= 4 && er->ExceptionInformation[2] && er->ExceptionInformation[3]) {
        // a C++ throw (MSVC ABI, x64: RVAs from the image base): its type names, and what() when std::exception is among them. A worker thread's uncaught
        // throw ends in abort() with no line: MSVC's terminate handler is per thread (the 8 GB laptop Ergo r1k_w10 at the first decode call)
        const char * base = (const char *) er->ExceptionInformation[3];
        const int32_t * ti = (const int32_t *) er->ExceptionInformation[2];
        const int32_t * cta = (const int32_t *) (base + ti[3]);
        for (int32_t i = 0; i < cta[0] && i < 8; ++i) {
            const int32_t * ct = (const int32_t *) (base + cta[1 + i]);
            const char * tname = base + ct[1] + 2 * sizeof(void *);
            fprintf(stderr, "FATAL:   thrown type %s\n", tname);
            if (strcmp(tname, ".?AVexception@std@@") == 0 && er->ExceptionInformation[1]) {
                const std::exception * e = (const std::exception *) ((const char *) er->ExceptionInformation[1] + ct[2]);
                fprintf(stderr, "FATAL:   what(): %s\n", e->what());
            }
        }
    }
    if (!mod && ep->ContextRecord) {   // a call through a dead pointer: no unwind data at that address, but the return addresses still lie on the stack (the first is the caller)
        const NT_TIB * tib = (const NT_TIB *) NtCurrentTeb();
        const void * const * sp = (const void * const *) ep->ContextRecord->Rsp;
        for (int i = 0, n = 0; i < 512 && n < 24 && (const void *) (sp + i + 1) <= tib->StackBase; ++i) {
            HMODULE m = nullptr;
            char mn[MAX_PATH] = "?";
            if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR) sp[i], &m)) { continue; }
            GetModuleFileNameA(m, mn, MAX_PATH);
            const char * sl = strrchr(mn, '\\');
            fprintf(stderr, "FATAL:   on the stack at +%d: %s+0x%llx\n", i * 8, sl ? sl + 1 : mn, (unsigned long long) ((const char *) sp[i] - (const char *) m));
            n++;
        }
    }
    {   // the throwing or faulting thread's stack (the filter runs on it before any unwind): module+offset per frame, for llvm-symbolizer with the build's PDB
        void * fr[32];
        const USHORT n = RtlCaptureStackBackTrace(0, 32, fr, nullptr);
        for (USHORT i = 0; i < n; ++i) {
            HMODULE m = nullptr;
            char mn[MAX_PATH] = "?";
            if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR) fr[i], &m)) { GetModuleFileNameA(m, mn, MAX_PATH); }
            const char * sl = strrchr(mn, '\\');
            fprintf(stderr, "FATAL:   #%u %s+0x%llx\n", (unsigned) i, sl ? sl + 1 : mn, (unsigned long long) ((const char *) fr[i] - (const char *) m));
        }
    }
    fflush(stderr);
    TerminateProcess(GetCurrentProcess(), 3);   // not _exit (DLL detach hung the crashed r1x_w10 server); no error box or report queue: the r1k_w10 server sat 18 minutes after its crash and the list waited on it
}
#endif

void common_init() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    _set_invalid_parameter_handler(fork_win_invalid_param);
    signal(SIGABRT, fork_win_sigabrt);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);   // abort() raises SIGABRT above instead of the silent fail-fast
    SetUnhandledExceptionFilter(fork_win_seh);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif

#if defined(__linux__)
    if (const std::string ca = ca_file_fork(getenv("SSL_CERT_FILE"), getenv("SSL_CERT_DIR"), [](const char * f) { return access(f, R_OK) == 0; }); !ca.empty()) { setenv("SSL_CERT_FILE", ca.c_str(), 0); }
#endif

    common_log_set_prefix(common_log_main(), true);
    common_log_set_timestamps(common_log_main(), true);

    llama_log_set(common_log_default_callback, NULL);
}

void common_params_print_info(const common_params & params, bool print_devices) {
#ifdef NDEBUG
    const char * build_type = "";
#else
    const char * build_type = " (debug)";
#endif
    COM_TRC("%s: build %d (%s) with %s for %s%s\n", __func__, llama_build_number(), llama_commit(), llama_compiler(), llama_build_target(), build_type);

    const int verbosity = common_log_get_verbosity_thold();
    COM_INF("%s: verbosity = %d (adjust with the `-lv N` CLI arg)\n", __func__, verbosity);
    if (verbosity >= LOG_LEVEL_INFO) { common_cpu_topo_print_fork(); }

    // device enumeration creates a primary context on CUDA backends, skip it when the caller does not own any device
    if (print_devices && verbosity >= LOG_LEVEL_TRACE) {
        COM_TRC("%s", "device_info:\n");
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            size_t free, total;
            ggml_backend_dev_memory(dev, &free, &total);
            COM_TRC("  - %-8s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), total / 1024 / 1024, free / 1024 / 1024);
        }
    }
    COM_TRC("%s\n", common_params_get_system_info(params).c_str());
}

std::string common_params_get_system_info(const common_params & params) {
    std::ostringstream os;

    os << "system_info: n_threads = " << params.cpuparams.n_threads;
    if (params.cpuparams_batch.n_threads != -1) {
        os << " (n_threads_batch = " << params.cpuparams_batch.n_threads << ")";
    }
#if defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    DWORD logicalProcessorCount = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    os << " / " << logicalProcessorCount << " | " << llama_print_system_info();
#else
    os << " / " << std::thread::hardware_concurrency() << " | " << llama_print_system_info();
#endif

    return os.str();
}

//
// String utils
//

std::string string_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

std::string string_strip(const std::string & str) {
    size_t start = 0;
    size_t end = str.size();
    while (start < end && std::isspace(str[start])) {
        start++;
    }
    while (end > start && std::isspace(str[end - 1])) {
        end--;
    }
    return str.substr(start, end - start);
}

std::string string_lcs(std::string_view a, std::string_view b) {
    if (a.empty() || b.empty()) return {};

    std::vector<std::vector<size_t>> dp(a.size() + 1, std::vector<size_t>(b.size() + 1, 0));
    size_t best_len = 0;
    size_t best_end_a = 0;

    for (size_t i = 1; i <= a.size(); ++i) {
        for (size_t j = 1; j <= b.size(); ++j) {
            if (a[i - 1] == b[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1] + 1;
                if (dp[i][j] > best_len) {
                    best_len = dp[i][j];
                    best_end_a = i;
                }
            }
        }
    }
    return std::string(a.substr(best_end_a - best_len, best_len));
}

std::string string_get_sortable_timestamp() {
    using clock = std::chrono::system_clock;

    const clock::time_point current_time = clock::now();
    const time_t as_time_t = clock::to_time_t(current_time);
    char timestamp_no_ns[100];
    std::strftime(timestamp_no_ns, 100, "%Y_%m_%d-%H_%M_%S", std::localtime(&as_time_t));

    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        current_time.time_since_epoch() % 1000000000).count();
    char timestamp_ns[11];
    snprintf(timestamp_ns, 11, "%09" PRId64, ns);

    return std::string(timestamp_no_ns) + "." + std::string(timestamp_ns);
}

void string_replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    std::string builder;
    builder.reserve(s.length());
    size_t pos = 0;
    size_t last_pos = 0;
    while ((pos = s.find(search, last_pos)) != std::string::npos) {
        builder.append(s, last_pos, pos - last_pos);
        builder.append(replace);
        last_pos = pos + search.length();
    }
    builder.append(s, last_pos, std::string::npos);
    s = std::move(builder);
}

std::string regex_escape(const std::string & s) {
    static const std::regex special_chars("[.^$|()*+?\\[\\]{}\\\\]");
    return std::regex_replace(s, special_chars, "\\$&");
}

std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::ostringstream result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            result << separator;
        }
        result << values[i];
    }
    return result.str();
}

std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);

    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    parts.push_back(str.substr(start));

    return parts;
}

std::string string_repeat(const std::string & str, size_t n) {
    if (n == 0) {
        return "";
    }

    std::string result;
    result.reserve(str.length() * n);

    for (size_t i = 0; i < n; ++i) {
        result += str;
    }

    return result;
}

std::string string_from(bool value) {
    return value ? "true" : "false";
}

std::string string_from(const std::vector<int> & values) {
    std::stringstream buf;

    buf << "[ ";
    bool first = true;
    for (auto e : values) {
        if (first) {
            first = false;
        } else {
            buf << ", ";
        }
        buf << std::to_string(e);
    }
    buf << " ]";

    return buf.str();
}

std::string string_from(const struct llama_context * ctx, const std::vector<llama_token> & tokens) {
    std::stringstream buf;

    buf << "[ ";

    bool first = true;
    for (const auto & token : tokens) {
        if (!first) {
            buf << ", ";
        } else {
            first = false;
        }

        auto detokenized = common_token_to_piece(ctx, token);

        buf << "'" << detokenized << "'"
            << ":" << std::to_string(token);
    }

    buf << " ]";

    return buf.str();
}

void string_process_escapes(std::string & input) {
    std::size_t input_len = input.length();
    std::size_t output_idx = 0;

    for (std::size_t input_idx = 0; input_idx < input_len; ++input_idx) {
        if (input[input_idx] == '\\' && input_idx + 1 < input_len) {
            switch (input[++input_idx]) {
                case 'n':  input[output_idx++] = '\n'; break;
                case 'r':  input[output_idx++] = '\r'; break;
                case 't':  input[output_idx++] = '\t'; break;
                case '\'': input[output_idx++] = '\''; break;
                case '\"': input[output_idx++] = '\"'; break;
                case '\\': input[output_idx++] = '\\'; break;
                case 'x':
                    // Handle \x12, etc
                    if (input_idx + 2 < input_len) {
                        const char x[3] = { input[input_idx + 1], input[input_idx + 2], 0 };
                        char *err_p = nullptr;
                        const long val = std::strtol(x, &err_p, 16);
                        if (err_p == x + 2) {
                            input_idx += 2;
                            input[output_idx++] = char(val);
                            break;
                        }
                    }
                    // fall through
                default:   input[output_idx++] = '\\';
                           input[output_idx++] = input[input_idx]; break;
            }
        } else {
            input[output_idx++] = input[input_idx];
        }
    }

    input.resize(output_idx);
}

bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides) {
    const char * sep = strchr(data, '=');
    if (sep == nullptr || sep - data >= 128) {
        COM_ERR("%s: malformed KV override '%s'\n", __func__, data);
        return false;
    }
    llama_model_kv_override kvo;
    std::strncpy(kvo.key, data, sep - data);
    kvo.key[sep - data] = 0;
    sep++;
    if (strncmp(sep, "int:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kvo.val_i64 = std::atol(sep);
    } else if (strncmp(sep, "float:", 6) == 0) {
        sep += 6;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT;
        kvo.val_f64 = std::atof(sep);
    } else if (strncmp(sep, "bool:", 5) == 0) {
        sep += 5;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
        if (std::strcmp(sep, "true") == 0) {
            kvo.val_bool = true;
        } else if (std::strcmp(sep, "false") == 0) {
            kvo.val_bool = false;
        } else {
            COM_ERR("%s: invalid boolean value for KV override '%s'\n", __func__, data);
            return false;
        }
    } else if (strncmp(sep, "str:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        if (strlen(sep) > 127) {
            COM_ERR("%s: malformed KV override '%s', value cannot exceed 127 chars\n", __func__, data);
            return false;
        }
        strncpy(kvo.val_str, sep, 127);
        kvo.val_str[127] = '\0';
    } else {
        COM_ERR("%s: invalid type for KV override '%s'\n", __func__, data);
        return false;
    }
    overrides.emplace_back(std::move(kvo));
    return true;
}

static inline bool glob_class_match(const char c, const char * pattern, const char * class_end) {
    const char * class_start = pattern;
    bool negated = false;

    if (*class_start == '!') {
        negated = true;
        class_start++;
    }

    // If first character after negation is ']' or '-', treat it as literal
    if (*class_start == ']' || *class_start == '-') {
        if (class_start < class_end && *class_start == c) {
            return !negated;
        }
        class_start++;
    }

    bool matched = false;

    while (class_start < class_end) {
        if (class_start + 2 < class_end && class_start[1] == '-' && class_start[2] != ']') {
            char start_char = *class_start;
            char end_char = class_start[2];
            if (c >= start_char && c <= end_char) {
                matched = true;
                break;
            }
            class_start += 3;
        } else {
            if (*class_start == c) {
                matched = true;
                break;
            }
            class_start++;
        }
    }

    return negated ? !matched : matched;
}

// simple glob: * matches non-/ chars, ** matches anything including /, [] matches character class
// only wildcards recurse, too many wildcards: no match
static bool glob_match(const char * pattern, const char * str, int depth = 0) {
    if (depth >= COMMON_RECURSIVE_LIMIT) {
        return false;
    }
    while (*pattern != '\0') {
        if (pattern[0] == '*' && pattern[1] == '*') {
            const char * p = pattern + 2;
            for (;; str++) {
                if (glob_match(p, str, depth + 1)) return true;
                if (*str == '\0') return false;
            }
        }
        if (*pattern == '*') {
            const char * p = pattern + 1;
            for (; *str != '\0' && *str != '/'; str++) {
                if (glob_match(p, str, depth + 1)) return true;
            }
            return glob_match(p, str, depth + 1);
        }
        if (*pattern == '?' && *str != '\0' && *str != '/') {
            pattern++;
            str++;
            continue;
        }
        if (*pattern == '[') {
            const char * class_end = pattern + 1;
            // If first character after '[' is ']' or '-', treat it as literal
            if (*class_end == ']' || *class_end == '-') {
                class_end++;
            }
            while (*class_end != '\0' && *class_end != ']') {
                class_end++;
            }
            if (*class_end == ']') {
                if (*str == '\0' || !glob_class_match(*str, pattern + 1, class_end)) return false;
                pattern = class_end + 1;
                str++;
                continue;
            }
            if (*str != '[') return false;
            pattern++;
            str++;
            continue;
        }
        if (*pattern != *str) return false;
        pattern++;
        str++;
    }
    return *str == '\0';
}

bool glob_match(const std::string & pattern, const std::string & str) {
    return glob_match(pattern.c_str(), str.c_str());
}

//
// Filesystem utils
//

// Validate if a filename is safe to use
// To validate a full path, split the path by the OS-specific path separator, and validate each part with this function
bool fs_validate_filename(const std::string & filename, bool allow_subdirs) {
    if (!filename.length()) {
        // Empty filename invalid
        return false;
    }
    if (filename.length() > 255) {
        // Limit at common largest possible filename on Linux filesystems
        // to avoid unnecessary further validation
        // (On systems with smaller limits it will be caught by the OS)
        return false;
    }

    size_t offset = 0;
    while (offset < filename.size()) {
        utf8_parse_result result = common_parse_utf8_codepoint(filename, offset);

        if (result.status != utf8_parse_result::SUCCESS) {
            return false;
        }
        uint32_t c = result.codepoint;

        if ((result.bytes_consumed == 2 && c < 0x80) ||
            (result.bytes_consumed == 3 && c < 0x800) ||
            (result.bytes_consumed == 4 && c < 0x10000)) {
            return false;
        }

        // Check for forbidden codepoints:
        // - Control characters
        // - Unicode equivalents of illegal characters
        // - UTF-16 surrogate pairs
        // - UTF-8 replacement character
        // - Byte order mark (BOM)
        // - Illegal characters: / \ : * ? " < > |
        if (c <= 0x1F // Control characters (C0)
            || c == 0x7F // Control characters (DEL)
            || (c >= 0x80 && c <= 0x9F) // Control characters (C1)
            || c == 0xFF0E // Fullwidth Full Stop (period equivalent)
            || c == 0x2215 // Division Slash (forward slash equivalent)
            || c == 0x2216 // Set Minus (backslash equivalent)
            || (c >= 0xD800 && c <= 0xDFFF) // UTF-16 surrogate pairs
            || c > 0x10FFFF // Max Unicode limit
            || c == 0xFFFD // Replacement Character (UTF-8)
            || c == 0xFEFF // Byte Order Mark (BOM)
            || c == ':' || c == '*' // Illegal characters
            || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            return false;
        }
        if (!allow_subdirs && (c == '/' || c == '\\')) {
            // Subdirectories not allowed, reject path separators
            return false;
        }
        offset += result.bytes_consumed;
    }

    // Reject any leading or trailing ' ', or any trailing '.', these are stripped on Windows and will cause a different filename
    // Unicode and other whitespace is not affected, only 0x20 space
    if (filename.front() == ' ' || filename.back() == ' ' || filename.back() == '.') {
        return false;
    }

    // Reject any ".." (currently stricter than necessary, it should be fine to just check for == ".." instead)
    if (filename.find("..") != std::string::npos) {
        return false;
    }

    // Reject "."
    if (filename == ".") {
        return false;
    }

    return true;
}

#ifdef _WIN32
std::string wstring_to_utf8(const std::wstring & str) {
    if (str.empty()) {
        return std::string();
    }

    int size = WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), NULL, 0, NULL, NULL);

    if (size <= 0) {
        return std::string();
    }

    std::string utf8(size, 0);
    WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), &utf8[0], size, NULL, NULL);

    return utf8;
}
#endif

void fs_write_atomic(const std::filesystem::path & path, const std::string & data, bool owner_only) {
    // a random suffix gives every writer its own temporary file, across processes and containers
    std::random_device rd;
    const uint64_t id = ((uint64_t) rd() << 32) | rd();

    std::error_code ec;
    std::filesystem::path path_tmp = path;
    path_tmp += "." + std::to_string(id) + ".tmp";

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream file(path_tmp, std::ios::binary);
#if !defined(_WIN32)
    if (owner_only && file.is_open()) {
        // before the data is written, the rename keeps the permissions
        std::filesystem::permissions(path_tmp, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write, ec);
        if (ec) {
            file.setstate(std::ios::failbit);
        }
    }
#else
    (void) owner_only;
#endif
    file << data;
    file.close();

    if (!file.fail()) {
        std::filesystem::rename(path_tmp, path, ec);
    }

    if (file.fail() || ec) {
        std::filesystem::remove(path_tmp, ec);
        throw std::runtime_error("failed to write file: " + path.string());
    }
}

bool fs_is_directory(const std::string & path) {
    std::filesystem::path dir(path);
    return std::filesystem::exists(dir) && std::filesystem::is_directory(dir);
}

std::string common_get_env(const std::string & name) {
    const char * value = std::getenv(name.c_str());
    return value == nullptr ? "" : value;
}

void common_set_env(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    _putenv_s(name.c_str(), value.c_str());
#else
    if (value.empty()) {
        unsetenv(name.c_str());
    } else {
        setenv(name.c_str(), value.c_str(), 1);
    }
#endif
}

#if !defined(_WIN32)
static std::filesystem::path get_home_directory() {
    std::filesystem::path home = common_get_env("HOME");
    if (!home.empty()) {
        return home;
    }
    const struct passwd * pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir || !*pw->pw_dir) {
        throw std::runtime_error("Failed to find $HOME directory");
    }
    return pw->pw_dir;
}
#endif

std::filesystem::path fs_get_cache_directory() {
    std::filesystem::path cache_directory = common_get_env("LLAMA_CACHE");
    if (!cache_directory.empty()) {
        return cache_directory;
    }
#if defined(_WIN32)
    cache_directory = common_get_env("LOCALAPPDATA");
    if (cache_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
#elif defined(__APPLE__)
    cache_directory = get_home_directory() / "Library/Caches";
#else
    cache_directory = common_get_env("XDG_CACHE_HOME");
    if (cache_directory.empty()) {
        cache_directory = get_home_directory() / ".cache";
    }
#endif
    return cache_directory / "llama.cpp";
}

std::filesystem::path fs_get_program_path() {
#if defined(_WIN32)
    wchar_t buf[32768] = { 0 };  // Large buffer to handle long paths
    DWORD len = GetModuleFileNameW(nullptr, buf, (DWORD) std::size(buf));
    if (len == 0 || len >= (DWORD) std::size(buf)) {
        throw std::runtime_error("GetModuleFileNameW failed or path too long");
    }
    return std::filesystem::path(buf);
#elif defined(__APPLE__) && defined(__MACH__)
    char small_path[PATH_MAX];
    uint32_t size = sizeof(small_path);

    if (_NSGetExecutablePath(small_path, &size) == 0) {
        // resolve any symlinks to get absolute path
        try {
            return std::filesystem::canonical(std::filesystem::path(small_path));
        } catch (...) {
            return std::filesystem::path(small_path);
        }
    } else {
        // buffer was too small, allocate required size and call again
        std::vector<char> buf(size);
        if (_NSGetExecutablePath(buf.data(), &size) == 0) {
            try {
                return std::filesystem::canonical(std::filesystem::path(buf.data()));
            } catch (...) {
                return std::filesystem::path(buf.data());
            }
        }
        throw std::runtime_error("_NSGetExecutablePath failed after buffer resize");
    }
#else
    char path[FILENAME_MAX];
    ssize_t count = readlink("/proc/self/exe", path, FILENAME_MAX);
    if (count <= 0) {
        throw std::runtime_error("failed to resolve /proc/self/exe");
    }
    return std::filesystem::path(std::string(path, count));
#endif
}

std::filesystem::path fs_get_program_folder() {
    static const std::filesystem::path res = [] {
        try {
            const auto folder = fs_get_program_path().parent_path();
            const auto trial  = folder / (".can-write-" + std::to_string(std::random_device()()));
            const bool can    = (bool) std::ofstream(trial);
            std::error_code ec;
            std::filesystem::remove(trial, ec);
            return can ? folder : std::filesystem::path();
        } catch (const std::exception &) { return std::filesystem::path(); }
    }();
    return res;
}

std::vector<std::filesystem::path> fs_get_download_folders() {
    std::vector<std::filesystem::path> res;
    const auto own = fs_get_program_folder();
    if (!own.empty() && common_get_env("LLAMA_CACHE").empty()) { res.push_back(own / "models"); }
    try { res.push_back(fs_get_cache_directory() / "models"); } catch (const std::exception &) { if (res.empty()) { throw; } }
    return res;
}

static std::filesystem::path fs_get_config_root() {
    std::filesystem::path config_directory;
#if defined(_WIN32)
    config_directory = common_get_env("APPDATA");
    if (config_directory.empty()) {
        throw std::runtime_error("Failed to find %APPDATA% directory");
    }
#else
    config_directory = common_get_env("XDG_CONFIG_HOME");
    if (config_directory.empty()) {
        config_directory = get_home_directory() / ".config";
    }
#endif
    return config_directory;
}

std::filesystem::path fs_get_legacy_config_directory() {
    return fs_get_config_root() / "llama.cpp";
}

std::filesystem::path fs_get_config_directory() {
    return fs_get_config_root() / "llama";
}

std::filesystem::path fs_get_data_directory() {
    std::filesystem::path data_directory = common_get_env("LLAMA_HOME");
    if (!data_directory.empty()) {
        return data_directory;
    }
#if defined(_WIN32)
    data_directory = common_get_env("LOCALAPPDATA");
    if (data_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
    return data_directory / "llama";
#else
    return get_home_directory() / ".llama";
#endif
}

std::filesystem::path fs_get_cache_file(const std::string & filename) {
    GGML_ASSERT(filename.find(DIRECTORY_SEPARATOR) == std::string::npos);
    std::error_code ec;
    std::filesystem::path cache_directory = fs_get_download_folders().front();
    try {
        const auto before = fs_get_cache_directory(); // where it was kept by earlier versions
        if (cache_directory == before / "models" || std::filesystem::exists(before / filename, ec)) { cache_directory = before; }
    } catch (const std::exception &) {}
    common_create_directories(cache_directory, ec);
    if (ec) {
        throw std::runtime_error("failed to create cache directory: " + cache_directory.string());
    }
    return cache_directory / filename;
}

//
// TTY utils
//

bool common_is_tty(FILE * file) {
#if defined(_WIN32)
    return _isatty(_fileno(file));
#else
    return isatty(fileno(file));
#endif
}

bool tty_can_use_colors() {
    // Check NO_COLOR environment variable (https://no-color.org/)
    if (const char * no_color = std::getenv("NO_COLOR")) {
        if (no_color[0] != '\0') {
            return false;
        }
    }

    // Check TERM environment variable
    if (const char * term = std::getenv("TERM")) {
        if (std::strcmp(term, "dumb") == 0) {
            return false;
        }
    }

    // Check if stdout and stderr are connected to a terminal
    // We check both because log messages can go to either
    return common_is_tty(stdout) || common_is_tty(stderr);
}

bool tty_enable_ansi() {
#if defined(_WIN32)
    // a Windows console renders ANSI sequences only in virtual terminal mode, pipes and files take them as is
    for (DWORD id : { STD_OUTPUT_HANDLE, STD_ERROR_HANDLE }) {
        HANDLE h    = GetStdHandle(id);
        DWORD  mode = 0;
        if (GetConsoleMode(h, &mode) && !SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
            return false;
        }
    }
#endif
    return true;
}

//
// Model utils
//

// TODO: move to common/sampling
static void common_init_sampler_from_model(
    const llama_model * model,
    common_params_sampling & sparams) {

    const uint64_t config = sparams.user_sampling_config;

    auto get_int32 = [&](const char * key, int32_t & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[64] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            int32_t v = strtol(buf, &end, 10);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    auto get_float = [&](const char * key, float & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[128] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            float v = strtof(buf, &end);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    // Sampling sequence
    if (!(config & common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS)) {
        char buf[512] = {0};
        if (llama_model_meta_val_str(model, llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE), buf, sizeof(buf)) > 0) {
            const std::vector<std::string> sampler_names = string_split<std::string>(std::string(buf), ';');
            if (!sampler_names.empty()) {
                sparams.samplers = common_sampler_types_from_names(sampler_names);
            }
        }
    }

    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_K),           sparams.top_k,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_K);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_P),           sparams.top_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIN_P),           sparams.min_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIN_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY), sparams.xtc_probability, common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD),   sparams.xtc_threshold,   common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TEMP),            sparams.temp,            common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TEMP);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N),  sparams.penalty_last_n,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT),  sparams.penalty_repeat,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT),        sparams.mirostat,        common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU),    sparams.mirostat_tau,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA),    sparams.mirostat_eta,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA);
}

struct common_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top

    common_threadpools threadpools;

    llama_model_ptr   model;
    llama_context_ptr context;

    std::vector<llama_adapter_lora_ptr> lora;

    std::vector<common_sampler_ptr> samplers;
    std::vector<llama_sampler_seq_config> samplers_seq_config;
};

// --moe-expert-cache default (-2): a MoE model whose weights don't fit in free VRAM gets the
// expert cache setup (experts in RAM, no repack, auto-sized cache, 2048 ubatch) so a plain
// `-m model` runs the fast path; explicit user settings are kept
// model file size, all splits (0 if unknown)

// split.count as stored in the file; a key of another type (a malformed or foreign file) counts as an unsplit file instead of aborting in gguf_get_val_u16
static uint32_t gguf_split_count(const struct gguf_context * gguf, int64_t id) {
    return gguf_get_kv_type(gguf, id) == GGUF_TYPE_UINT16 ? gguf_get_val_u16(gguf, id) : 1;
}

static size_t common_model_file_size(const std::string & path_model) {
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * gguf = gguf_init_from_file(path_model.c_str(), gp);
    if (!gguf) {
        return 0;
    }
    const int64_t id = gguf_find_key(gguf, "split.count");
    const uint32_t n_split = id < 0 ? 1 : std::max<uint32_t>(1, gguf_split_count(gguf, id));
    gguf_free(gguf);
    size_t size = 0;
    char prefix[4096], path[4096];
    const bool split = n_split > 1 && llama_split_prefix(prefix, sizeof(prefix), path_model.c_str(), 0, n_split);
    for (uint32_t i = 0; i < n_split; i++) {
        if (split) {
            llama_split_path(path, sizeof(path), prefix, i, n_split);
        }
        std::error_code ec;
        const size_t s = std::filesystem::file_size(split ? std::string(path) : path_model, ec);
        size += ec ? 0 : s;
    }
    return size;
}

// bytes of the tensors whose name passes match, over all splits
static size_t common_model_tensor_bytes(const std::string & path_model, bool (*match)(const char *)) {
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g0 = gguf_init_from_file(path_model.c_str(), gp);
    if (!g0) {
        return 0;
    }
    const int64_t id = gguf_find_key(g0, "split.count");
    const uint32_t n_split = id < 0 ? 1 : std::max<uint32_t>(1, gguf_split_count(g0, id));
    gguf_free(g0);
    char prefix[4096], path[4096];
    const bool split = n_split > 1 && llama_split_prefix(prefix, sizeof(prefix), path_model.c_str(), 0, n_split);
    size_t bytes = 0;
    for (uint32_t k = 0; k < n_split; k++) {
        if (split) {
            llama_split_path(path, sizeof(path), prefix, k, n_split);
        }
        gguf_context * g = gguf_init_from_file(split ? path : path_model.c_str(), gp);
        if (!g) {
            continue;
        }
        for (int64_t t = 0; t < gguf_get_n_tensors(g); t++) {
            if (match(gguf_get_tensor_name(g, t))) {
                bytes += gguf_get_tensor_size(g, t);
            }
        }
        gguf_free(g);
    }
    return bytes;
}

// the type most bytes of the file's (first split's) matrices have
static ggml_type common_model_main_type(const std::string & path_model) {
    std::map<ggml_type, size_t> bytes;
    if (gguf_context * g = gguf_init_from_file(path_model.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr })) {
        for (int64_t t = 0; t < gguf_get_n_tensors(g); t++) { bytes[gguf_get_tensor_type(g, t)] += gguf_get_tensor_size(g, t); }
        gguf_free(g);
    }
    const auto it = std::max_element(bytes.begin(), bytes.end(), [](const auto & x, const auto & y) { return x.second < y.second; });
    return it == bytes.end() ? GGML_TYPE_Q4_K : it->first;
}

// bytes of the routed-expert tensors (*_exps), over all splits: the rest of the file is what the GPU has to hold before a cache slot fits
// bytes of the tensors that need no VRAM for the expert cache to fit: the experts and the (per-layer) token embeddings
static size_t common_model_expert_bytes(const std::string & path_model) {
    // the experts, and the token embeddings: they stay in host memory (a lookup, one row per token, e.g. the 26.8 GiB per_layer_token_embd of Qwen3.8-Flash-Next),
    // so neither counts against the VRAM the cache needs besides the non-expert weights
    return common_model_tensor_bytes(path_model, [](const char * name) { return strstr(name, "_exps") != nullptr || strstr(name, "token_embd") != nullptr; });
}

// a model file without experts (expert_count 0 or none); false when there is no readable file (a router server has no model of its own)
bool common_model_dense_fork(const std::string & path);
bool common_model_dense_fork(const std::string & path) {
    if (path.empty()) { return false; }
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) { return false; }
    const int64_t ia = gguf_find_key(g, "general.architecture");
    const int64_t ie = ia < 0 ? -1 : gguf_find_key(g, (std::string(gguf_get_val_str(g, ia)) + ".expert_count").c_str());
    const bool dense = ia >= 0 && (ie < 0 || (gguf_get_kv_type(g, ie) == GGUF_TYPE_UINT32 && gguf_get_val_u32(g, ie) == 0));
    gguf_free(g);
    return dense;
}

// this start makes an expert pool on the cards: a model with experts always, a dense one by dense_pool_on (the --mmproj file then needs no room beside it)
bool common_pool_expected_fork(const common_params & params);
bool common_pool_expected_fork(const common_params & params) {
    const char * alias = llama_moe_get_opt("alias");
    if (params.fork_off || (alias && atoi(alias) == 0)) { return false; }
    return !common_model_dense_fork(params.model.path) || dense_pool_on(params.fork_off, 1, llama_moe_get_opt("dense-pool"), params.n_parallel <= 1 || params.kv_unified, params.embedding);
}

// each layer's dense bytes (blk.N tensors that are not experts), over all splits; the vector's size is the layer count
static std::vector<double> common_model_dense_per_layer(const std::string & path_model) {
    std::vector<double> v;
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g0 = gguf_init_from_file(path_model.c_str(), gp);
    if (!g0) { return v; }
    const int64_t id = gguf_find_key(g0, "split.count");
    const uint32_t n_split = id < 0 ? 1 : std::max<uint32_t>(1, gguf_split_count(g0, id));
    gguf_free(g0);
    char prefix[4096], path[4096];
    const bool split = n_split > 1 && llama_split_prefix(prefix, sizeof(prefix), path_model.c_str(), 0, n_split);
    for (uint32_t k = 0; k < n_split; k++) {
        if (split) { llama_split_path(path, sizeof(path), prefix, k, n_split); }
        gguf_context * g = gguf_init_from_file(split ? path : path_model.c_str(), gp);
        if (!g) { continue; }
        for (int64_t t = 0; t < gguf_get_n_tensors(g); t++) {
            const char * name = gguf_get_tensor_name(g, t);
            int il = -1;
            if (sscanf(name, "blk.%d.", &il) == 1 && il >= 0 && strstr(name, "_exps") == nullptr) {
                if ((size_t) il >= v.size()) { v.resize((size_t) il + 1, 0.0); }
                v[(size_t) il] += (double) gguf_get_tensor_size(g, t);
            }
        }
        gguf_free(g);
    }
    return v;
}

// free memory summed over GPUs, of the largest GPU, and the GPU count
static std::string g_gpu_id;       // the GPUs' names and PCI bus ids, hashed: identifies the hardware (and the slot, so the link) in the placement record
static std::vector<ggml_backend_dev_t> g_gpu_used;   // the GPUs whose memory the placement counts
// the expert cache placement of this start, for the draft room check (common_spec_auto, common_spec_draft_room_fork): 0 when no cache runs
static double g_place_cache_need = 0.0, g_place_vram_free = 0.0, g_place_ring_min = 0.0;
static bool   g_shared_ram_place = false; // the placement found GPU memory not faster than RAM (common_moe_cache_auto_impl): the weights are not pinned (common_auto_pin)
static bool   g_gpu_shared_only = false; // every GPU in use shares system RAM (integrated: 780M, Strix Halo): an expert cache would only copy RAM to RAM
static size_t g_gpu_total_max = 0; // fallback identity when the backend has no PCI id; free VRAM is not used: it moves with every browser tab

// the slot of a GPU, "x16g4": negotiated link width (idle cards keep their width, only the speed drops) and the highest speed the card and its parent port
// both support (the card alone says x16 in an x4 slot). Linux sysfs; empty: unknown
std::string common_pci_slot(const char * bus_id) {
#ifdef __linux__
    if (!bus_id || strlen(bus_id) < 12) { return ""; }
    std::string id = bus_id + (strlen(bus_id) - 12);   // "0000:01:00.0" whether the backend wrote 4 or 8 domain digits
    for (char & c : id) { c = (char) tolower((unsigned char) c); }
    const std::string dir = "/sys/bus/pci/devices/" + id;
    auto rd = [](const std::string & f) {
        std::string v;
        if (FILE * fp = fopen(f.c_str(), "r")) {
            char b[64] = {0};
            if (fgets(b, sizeof b, fp)) { v = b; }
            fclose(fp);
        }
        while (!v.empty() && isspace((unsigned char) v.back())) { v.pop_back(); }
        return v;
    };
    const std::string w = rd(dir + "/current_link_width");
    if (w.empty() || w == "0") { return ""; }
    double gts = atof(rd(dir + "/max_link_speed").c_str());   // "16.0 GT/s PCIe"
    char real[PATH_MAX];
    if (realpath(dir.c_str(), real)) {
        std::string r = real;
        const size_t cut = r.find_last_of('/');
        if (cut != std::string::npos && cut > 0) {
            const double pg = atof(rd(r.substr(0, cut) + "/max_link_speed").c_str());   // the parent port: the slot
            if (pg > 0 && (gts <= 0 || pg < gts)) { gts = pg; }
        }
    }
    const int gen = gts >= 32 ? 5 : gts >= 16 ? 4 : gts >= 8 ? 3 : gts >= 5 ? 2 : gts > 0 ? 1 : 0;
    return "x" + w + "g" + std::to_string(gen);
#else
    GGML_UNUSED(bus_id);
    return "";
#endif
}

static void common_gpu_free(size_t & total, size_t & max, int & n, const std::vector<ggml_backend_dev_t> & sel = {}) {
    total = max = 0;
    n = 0;
    g_gpu_total_max = 0;
    std::vector<std::string> ids, seen;
    g_gpu_used.clear();
    bool any_dgpu = sel.empty() && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
    for (ggml_backend_dev_t d : sel) { any_dgpu = any_dgpu || (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU); }   // -dev lists end with a nullptr
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        // -dev picks the devices that count; else the discrete GPUs, or the integrated ones when there is no discrete GPU (as the model loader does)
        const bool want = !sel.empty() ? std::find(sel.begin(), sel.end(), dev) != sel.end()
                        : ggml_backend_dev_is_gpu(dev) ||
                          (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) == nullptr);
        if (!want) {
            continue;
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        // one card seen by two backends (4060 as CUDA0 and Vulkan1) counts once, as the model loader uses it once (13.9 GiB "free" on an 8 GiB card)
        if (props.device_id && std::find(seen.begin(), seen.end(), std::string(props.device_id)) != seen.end()) {
            continue;
        }
        if (props.device_id) {
            seen.push_back(props.device_id);
        }
        size_t free, tot;
        ggml_backend_dev_memory(dev, &free, &tot);
        // an integrated GPU's memory is system RAM: next to a discrete GPU it is no VRAM (780M + 4060: 22 GiB "free", a model of 11 GiB "fits" and got no expert cache)
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU || !any_dgpu) {
            total += free;
            max    = std::max(max, free);
            g_gpu_total_max = std::max(g_gpu_total_max, tot);
            g_gpu_used.push_back(dev);
        }
        ids.push_back(std::string(ggml_backend_dev_name(dev)) + "|" + (props.device_id ? props.device_id : "") + "|" + common_pci_slot(props.device_id) + "|" + std::to_string(tot >> 30));
        n++;
    }
    g_gpu_shared_only = n > 0 && !any_dgpu;
    std::sort(ids.begin(), ids.end());   // the order the backend lists them in does not matter
    uint32_t h = 2166136261u;            // FNV-1a: the same on every platform, so a state file can move with its machine
    for (const auto & id : ids) { for (char c : id) { h = (h ^ (uint8_t) c) * 16777619u; } h *= 16777619u; }
    g_gpu_id = string_format("%08x", h);
    if (const char * lg = llama_moe_get_opt("log"); lg && strchr(lg, 'g')) {   // --moe log=g
         for (const auto & id : ids) { LOG_INF("%s: GPU identity of the placement record: %s -> %s\n", __func__, id.c_str(), g_gpu_id.c_str()); } }
}

// RAM that can be used without swapping: Linux MemAvailable (free + reclaimable page cache), 0 if unknown
// with_pool: also the free pages of a reserved huge page pool (1 GiB and 2 MiB, Linux): MemAvailable does not count them, but the pinned weights buffer is taken
// from exactly those pages, so for the decision to pin they are available RAM (a 100 GiB pool left 21 GiB "available" and a 109 GiB model fell back to mmap)
// --moe sim-ram: bytes the simulated machine has less than this one (common_hog)
static size_t common_sim_ram_held() {
    const char * h = llama_moe_get_opt("sim-ram-held");
    return h ? (size_t) strtoull(h, nullptr, 10) : 0;
}

// the RAM of the machine, huge pages included; 0 when unknown
static size_t common_ram_total() {
    size_t t = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX st = {};
    st.dwLength = sizeof(st);
    t = GlobalMemoryStatusEx(&st) ? (size_t) st.ullTotalPhys : 0;
#elif defined(__linux__)
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    t = pages > 0 && page > 0 ? (size_t) pages * (size_t) page : 0;
#endif
    // --moe sim-ram: what the hog holds is not the simulated machine's RAM (a 32 GiB run kept the two-card machine's 125.8 GiB margins and freeze guard)
    if (const char * h = llama_moe_get_opt("sim-ram-held")) { t -= std::min(t, (size_t) strtoull(h, nullptr, 10)); }
    return t;
}

extern "C" size_t ggml_sim_commit_left_fork(void);   // ggml-backend.cpp: GGML_SIM_COMMIT_MB, Windows' commit limit emulated (tests)
static size_t common_ram_available(bool with_pool = false) {
#if defined(_WIN32)
    GGML_UNUSED(with_pool);
    // fork: the commit left (RAM + page file) and a job's limit count too: the pinned weights are committed, and a free-RAM reading pinned them beside too little
    // commit for the rest (Inkling 2 Mini on the 8 GB laptop with the page file unable to grow: "bad allocation" at the first decode)
    const size_t a = host_room_fork();
    return a - ggml_sim_ram_sub_fork(a, common_sim_ram_held());
#elif defined(__linux__)
    size_t cma_kb = 0;   // free CMA pages are in MemAvailable but take no pinned page (the two-card machine: 9.4 GiB with CmaTotal 0): never counted
    { std::ifstream cf("/proc/meminfo"); std::string ck; size_t cv = 0; while (cf >> ck >> cv) { if (ck == "CmaFree:") { cma_kb = cv; break; } } }
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kb = 0;
    while (f >> key >> kb) {
        if (key == "MemAvailable:") {
            kb -= std::min(kb, cma_kb);
            size_t pool = 0;
            if (with_pool) {
                for (const auto & hp : { std::make_pair("/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages", (size_t) 1 << 30),
                                         std::make_pair("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages",    (size_t) 2 << 20) }) {
                    std::ifstream pf(hp.first);
                    size_t n = 0;
                    if (pf >> n) { pool += n * hp.second; }
                }
            }
            if (with_pool) {   // a warm weights cache (GGML_CUDA_HUGEFS) holds pool pages already: its files are the pinned buffer the load maps, so they count too
                if (const char * hd = getenv("GGML_CUDA_HUGEFS")) {
                    std::error_code ec;
                    for (const auto & e : std::filesystem::directory_iterator(hd, ec)) {
                        if (e.is_regular_file(ec) && e.path().extension() == ".w") { pool += (size_t) e.file_size(ec); }
                    }
                }
            }
            size_t mem = kb * 1024;
            // container limit (cgroup v2): MemAvailable is the host's, the container is killed at memory.max (rented box: 85 GiB limit, 89.7 GiB pin budget, OOM kill
            // during the load). Headroom = limit - (usage - page cache, which is reclaimable).
            {
                std::ifstream mx("/sys/fs/cgroup/memory.max"), cu("/sys/fs/cgroup/memory.current"), st("/sys/fs/cgroup/memory.stat");
                size_t lim = 0, cur = 0, file = 0;
                if ((mx >> lim) && (cu >> cur) && lim < ((size_t) 1 << 60)) {
                    std::string k; size_t v = 0;
                    while (st >> k >> v) { if (k == "file") { file = v; break; } }
                    const size_t used = cur > file ? cur - file : 0;
                    mem = std::min(mem, lim > used ? lim - used : (size_t) 0);
                }
            }
            return mem - ggml_sim_ram_sub_fork(mem, common_sim_ram_held()) + pool;
        }
        f.ignore(256, '\n');
    }
    return 0;
#else
    return 0;
#endif
}

// fork: { free, all } bytes of RAM, for the .. stats .. of a chat
std::pair<size_t, size_t> common_ram_fork() { return { common_ram_available(), common_ram_total() }; }
// bytes of RAM this process holds: weights, caches and pinned memory, without the files that the system only keeps cached
size_t common_ram_used_fork() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pm = {};
    return K32GetProcessMemoryInfo(GetCurrentProcess(), &pm, sizeof pm) ? pm.WorkingSetSize : 0;
#elif defined(__linux__)
    std::ifstream f("/proc/self/status");
    std::string line;
    size_t kib = 0;
    while (std::getline(f, line)) {
        if (line.rfind("RssAnon:", 0) == 0 || line.rfind("RssShmem:", 0) == 0) { kib += std::strtoull(line.c_str() + line.find(':') + 1, nullptr, 10); }
    }
    return kib * 1024;
#else
    return 0;
#endif
}

// bytes swapped out since boot (Linux), to notice when pinning the weights pushed the system into swap
static size_t common_swap_out_bytes() {
#if defined(__linux__)
    std::ifstream f("/proc/vmstat");
    std::string key;
    size_t n = 0;
    while (f >> key >> n) {
        if (key == "pswpout") {
            return n * 4096;
        }
    }
#endif
    return 0;
}

// speculative defaults from model size vs free VRAM: the tuner's starting depth and, unless set,
// the max draft depth (recurrent-state rollback buffers are sized by it, so it costs VRAM)
// fork: where the draft depth the server's tuner settled on is stored: [spec <target file> + <draft file>] depth.<GPU names> = <depth>
// (one key per GPU set: the best depth depends on what runs on the CPU). Empty section: nothing to store (no draft model file).
std::pair<std::string, std::string> common_spec_state_key(const common_params & params) {
    auto base = [](const std::string & p) { const size_t sl = p.find_last_of("/\\"); return sl == std::string::npos ? p : p.substr(sl + 1); };
    const std::string dft = params.speculative.has_dft() ? base(params.speculative.draft.mparams.path) : std::string("mtp");
    std::string gpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        if (!params.devices.empty() && std::find(params.devices.begin(), params.devices.end(), d) == params.devices.end()) { continue; }
        gpus += (gpus.empty() ? "" : "+") + std::string(ggml_backend_dev_description(d));
    }
    for (char & c : gpus) { if (c == ' ' || c == '=') { c = '_'; } }
    return { "spec " + base(params.model.path) + " + " + dft, "depth." + (gpus.empty() ? std::string("cpu") : gpus) };
}

// fork: the weight bytes the fitter leaves in RAM for the stock layer split of this start (place_estimate's host_bytes). The fit runs on a copy of the
// params as the load would run it, and the model tensors its host overrides match are summed (Inkling 2 Mini on two 3090s: 6.2 GiB, which
// cost the split 40% decode). 0 when the fit is off or keeps every weight on the cards.
void common_fit_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams);
static double place_split_host_bytes(const common_params & params) {
    if (!params.fit_params) { return 0; }
    common_params p = params;
    auto mp = common_model_params_to_llama(p);
    auto cp = common_context_params_to_llama(p);
    common_fit_apply(p, mp, cp);
    std::vector<std::regex> host;
    for (const auto & o : p.tensor_buft_overrides) { if (o.pattern && o.buft && ggml_backend_buft_is_host(o.buft)) { host.emplace_back(o.pattern); } }
    double bytes = 0;
    for (const auto & path : host.empty() ? std::vector<std::string>() : p.model.get_paths()) {
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(path.c_str(), gp);
        if (!g) { continue; }
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            const std::string n = gguf_get_tensor_name(g, i);
            for (const auto & r : host) { if (std::regex_search(n, r)) { bytes += (double) gguf_get_tensor_size(g, i); break; } }
        }
        gguf_free(g);
    }
    return bytes;
}

// fork: the draft a start uses when none was asked for.
// The candidates: the drafts beside the target (spec_auto_compatible), the target's own MTP layers, no
// draft. Each start runs one; the server records its decode time per token at the end of each request ([spec-auto <target>] <candidate>.<GPUs>);
// the pick is the first candidate never measured, then the fastest (common/spec-auto-fork.h). --moe spec-auto=0: off (a start without -md and
// --spec-type drafts nothing, as before).
static bool spec_types_none(const common_params & params) {
    return std::all_of(params.speculative.types.begin(), params.speculative.types.end(), [](auto t) { return t == COMMON_SPECULATIVE_TYPE_NONE; });
}
static std::pair<std::string, std::string> g_spec_auto_key;   // where this start's request times go (empty: no pick made)
static bool g_spec_auto_picked = false;                        // a draft this start runs because of the pick: common_spec_auto keeps it (no size guess)
static std::string g_spec_auto_none;                           // the "none" key of this start: a request the picked free draft sat out is recorded there
struct spec_auto_other { std::string name, path; common_speculative_type type; double ms_tok; };
static std::vector<spec_auto_other> g_spec_auto_others;        // the draft files the pick left, the fastest measured first: common_spec_auto takes one when the pick finds no room
std::pair<std::string, std::string> common_spec_auto_key_fork() { return g_spec_auto_key; }

static spec_auto_meta spec_auto_read_meta(const std::string & path) {
    spec_auto_meta m;
    std::error_code ec;
    m.bytes = (uint64_t) std::filesystem::file_size(path, ec);
    ggml_context * meta = nullptr;   // the tensors' shapes
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file_long_names(path.c_str(), gp);
    if (!g) { return m; }
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING) { m.arch = gguf_get_val_str(g, ka); }
    const int64_t ke = gguf_find_key(g, (m.arch + ".embedding_length").c_str());
    if (ke >= 0) { m.n_embd = gguf_get_kv_type(g, ke) == GGUF_TYPE_UINT64 ? (int64_t) gguf_get_val_u64(g, ke) : (int64_t) gguf_get_val_u32(g, ke); }
    const int64_t keo = gguf_find_key(g, (m.arch + ".embedding_length_out").c_str());
    if (keo >= 0 && gguf_get_kv_type(g, keo) == GGUF_TYPE_UINT32) { m.n_embd_out = (int64_t) gguf_get_val_u32(g, keo); }
    const int64_t kc = gguf_find_key(g, (m.arch + ".context_length").c_str());
    if (kc >= 0) { m.n_ctx_train = gguf_get_kv_type(g, kc) == GGUF_TYPE_UINT64 ? (int64_t) gguf_get_val_u64(g, kc) : (int64_t) gguf_get_val_u32(g, kc); }
    const int64_t kt = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (kt >= 0 && gguf_get_kv_type(g, kt) == GGUF_TYPE_ARRAY) { m.n_vocab = (int64_t) gguf_get_arr_n(g, kt); }
    const int64_t kb = gguf_find_key(g, (m.arch + ".block_count").c_str());
    if (kb >= 0 && gguf_get_kv_type(g, kb) == GGUF_TYPE_UINT32) { m.n_layer = (int64_t) gguf_get_val_u32(g, kb); }
    auto loop_key = [&](const char * k) -> int64_t {
        const int64_t i = gguf_find_key(g, (m.arch + ".loop." + k).c_str());
        return i >= 0 && gguf_get_kv_type(g, i) == GGUF_TYPE_UINT32 ? (int64_t) gguf_get_val_u32(g, i) : -1;
    };
    m.n_layer = spec_auto_layers(m.n_layer, loop_key("start"), loop_key("end"), loop_key("count"));
    if (m.arch == "dflash") {
        const int64_t kv = gguf_find_key(g, "dflash.vocab_size");   // a draft file without a tokenizer (Ergo's DSpark)
        if (m.n_vocab == 0 && kv >= 0 && gguf_get_kv_type(g, kv) == GGUF_TYPE_UINT32) { m.n_vocab = (int64_t) gguf_get_val_u32(g, kv); }
        const int64_t kl = gguf_find_key(g, "dflash.target_layers");
        const ggml_tensor * fc = ggml_get_tensor(meta, "fc.weight");
        if (kl >= 0 && gguf_get_kv_type(g, kl) == GGUF_TYPE_ARRAY && gguf_get_arr_n(g, kl) > 0) {
            const size_t n = gguf_get_arr_n(g, kl);
            const auto   t = gguf_get_arr_type(g, kl);
            if (fc && fc->ne[0] % (int64_t) n == 0) { m.n_in = fc->ne[0] / (int64_t) n; }
            if (t == GGUF_TYPE_INT32 || t == GGUF_TYPE_UINT32) {
                const int32_t * v = (const int32_t *) gguf_get_arr_data(g, kl);
                m.last_in = *std::max_element(v, v + n);
            }
        }
    }
    gguf_free(g);
    ggml_free(meta);
    const auto types = common_speculative_types_from_gguf(path);
    m.dflash = m.arch == "dflash";
    m.mtp    = !m.dflash && std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != types.end();
    return m;
}

// whether a start of that model may run this file as its draft, for a list of models: a file is read once
bool common_draft_for_fork(const std::string & model, const std::string & draft) {
    static std::mutex mutex;
    static std::map<std::string, spec_auto_meta> read;
    std::lock_guard<std::mutex> lock(mutex);
    const auto meta = [&](const std::string & path) -> const spec_auto_meta & {
        std::error_code ec;
        const std::string key = path + "|" + std::to_string(std::filesystem::file_size(path, ec));
        auto it = read.find(key);
        if (it == read.end()) { it = read.emplace(key, spec_auto_read_meta(path)).first; it->second.bytes = common_model_file_size(path); }
        return it->second;
    };
    return spec_auto_compatible(meta(model), meta(draft));
}

void common_spec_auto_pick_fork(common_params & params) {
    // on by default, behind the KV room check (spec_auto_room_ok): the start without a draft runs first and records the KV capacity it measured; a draft
    // runs only when its weights leave that capacity, capped at the model's context, unchanged (bug-log 31: the 8 GB laptop 8 GB Qwen3.8, the 1.8 GiB MTP head left
    // room for 8960 q4_0 tokens and a 14810-token request was refused). --moe spec-auto=0: off
    const char * opt = llama_moe_get_opt("spec-auto");
    if (params.fork_off || (opt && atoi(opt) == 0)) { return; }   // --fork off drafts only what the user asked for, as stock does
    if (!spec_types_none(params) || params.speculative.has_dft() || params.model.path.empty()) { return; }   // the user chose
    namespace fs = std::filesystem;
    const fs::path tp(params.model.path);
    spec_auto_meta tgt = spec_auto_read_meta(params.model.path);
    tgt.bytes = common_model_file_size(params.model.path);
    // the target's own shards: "<name>-00001-of-00003.gguf" and its siblings
    std::string stem = tp.filename().string();
    const size_t of = stem.find("-of-");
    const std::string shard_base = of != std::string::npos && of >= 6 ? stem.substr(0, of - 6) : std::string();
    std::vector<std::string> names, paths;
    std::vector<std::vector<common_speculative_type>> types;
    std::vector<uint64_t> dbytes;   // the bytes a candidate adds beside the target (its file; 0 for none and the target's own MTP layers)
    names.push_back("none"); paths.push_back(""); types.push_back({ COMMON_SPECULATIVE_TYPE_NONE }); dbytes.push_back(0);   // first: it measures the KV room
    std::error_code ec;
    std::vector<fs::path> files;
    for (const auto & e : fs::directory_iterator(tp.parent_path().empty() ? fs::path(".") : tp.parent_path(), ec)) {
        if (e.is_regular_file(ec) && e.path().extension() == ".gguf") { files.push_back(e.path()); }
    }
    std::sort(files.begin(), files.end());
    for (const auto & f : files) {
        const std::string n = f.filename().string();
        if (f == tp || (!shard_base.empty() && n.rfind(shard_base, 0) == 0)) { continue; }
        if (n.find("-of-") != std::string::npos && n.find("-00001-of-") == std::string::npos) { continue; }   // a later shard of another model
        const spec_auto_meta d = spec_auto_read_meta(f.string());
        if (!spec_auto_compatible(tgt, d)) { continue; }
        names.push_back(n); paths.push_back(f.string());
        types.push_back({ d.dflash ? COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH : COMMON_SPECULATIVE_TYPE_DRAFT_MTP }); dbytes.push_back(d.bytes);
    }
    if (tgt.mtp) { names.push_back("mtp"); paths.push_back(""); types.push_back({ COMMON_SPECULATIVE_TYPE_DRAFT_MTP }); dbytes.push_back(0); }   // the target's own MTP layers
    // copies of the text (ngram-mod) are no candidate: they go in front of whatever is picked, none included (common_spec_copies_fork).
    // User: ngram and MTP are picked by the planner when they pay, no forced cells; the server logs the source per token position.
    if (names.size() == 1) {   // only none: the lookup alone
        LOG_WRN("DECISION spec_auto: none (no draft file or MTP layers beside the model; --moe spec-auto=0: off)\n");
        return;
    }
    const std::string gpus = common_spec_state_key(params).second.substr(6);   // "depth.<GPUs>"
    const std::string sect = "spec-auto " + tp.filename().string();
    std::vector<spec_auto_rec> recs;
    std::string said;
    for (const auto & n : names) {
        char b[64] = {0};
        const bool have = llama_state_get(sect.c_str(), (n + "." + gpus).c_str(), b, sizeof b);
        recs.push_back(have ? spec_auto_rec_parse(b) : spec_auto_rec{});
        char x[160]; snprintf(x, sizeof x, "%s%s %s", said.empty() ? "" : ", ", n.c_str(), recs.back().n ? (std::to_string(recs.back().ms_tok).substr(0, 6) + " ms/token x" + std::to_string(recs.back().n)).c_str() : "not measured");
        said += x;
    }
    // the start check and the answers unload a draft that does not pay, and a request the KV cannot hold beside it sends it out (server-context.cpp): it may load at once
    auto on = [](const char * key) { const char * o = llama_moe_get_opt(key); return !o || atoi(o) != 0; };
    const bool checked = on("draft-start-check") && on("draft-unload");
    // the KV room: the capacity the start without a draft measured (none.<GPUs>.cap); a candidate whose bytes would lower it leaves the pick
    spec_auto_cap none_cap;
    {
        char b[96] = {0};
        if (llama_state_get(sect.c_str(), ("none." + gpus + ".cap").c_str(), b, sizeof b)) { none_cap = spec_auto_cap_parse(b); }
    }
    std::string room;
    {
        std::vector<std::string> n2, p2; std::vector<std::vector<common_speculative_type>> t2; std::vector<spec_auto_rec> r2;
        for (size_t i = 0; i < names.size(); ++i) {
            const bool ok = i == 0 || checked || spec_auto_room_ok(none_cap, dbytes[i], tgt.n_ctx_train);
            if (i > 0) {
                char x[200];
                snprintf(x, sizeof x, "%s%s: %s", room.empty() ? "" : "; ", names[i].c_str(), dbytes[i] == 0 ? "no bytes beside the target: fits" : checked ? "leaves for a request that needs it" : none_cap.k4 == 0 ? "waits for the start without a draft to measure the KV room" :
                         (std::to_string(none_cap.k4) + " q4_0 tokens without it, " + std::to_string(none_cap.k4 - std::min<uint64_t>(none_cap.k4, spec_auto_room_lost(none_cap, dbytes[i]))) +
                          " with it, f16 holds " + std::to_string(none_cap.f16) + " without it" + (ok ? ": fits" : ": out (a request the cards hold at f16 would not fit at q4_0)")).c_str());
                room += x;
            }
            if (!ok) { continue; }
            n2.push_back(names[i]); p2.push_back(paths[i]); t2.push_back(types[i]); r2.push_back(recs[i]);
        }
        names = n2; paths = p2; types = t2; recs = r2;
    }
    std::vector<bool> free(names.size());
    for (size_t i = 0; i < names.size(); ++i) { free[i] = names[i] == "mtp"; }   // the target's own MTP layers: no file beside it
    const size_t k = spec_auto_pick(names, recs, free, checked);
    g_spec_auto_key = { sect, names[k] + "." + gpus };
    g_spec_auto_picked = names[k] != "none";
    g_spec_auto_none = free[k] ? "none." + gpus : std::string();
    g_spec_auto_others.clear();
    for (size_t i = 0; i < names.size(); ++i) {   // files only; 1e6 ms: it did not load before (common_spec_auto_failed_fork)
        if (i == k || paths[i].empty() || (recs[i].n > 0 && recs[i].ms_tok >= 1e6)) { continue; }
        g_spec_auto_others.push_back({ names[i], paths[i], types[i][0], recs[i].n > 0 ? recs[i].ms_tok : 1e6 });
    }
    std::stable_sort(g_spec_auto_others.begin(), g_spec_auto_others.end(), [](const auto & a, const auto & b) { return a.ms_tok < b.ms_tok; });
    params.speculative.types = types[k];   // copies of the text go in front of it (common_spec_copies_fork)
    if (!paths[k].empty()) { params.speculative.draft.mparams.path = paths[k]; }
    LOG_WRN("DECISION spec_auto: %s (%s; candidates: %s; KV room: %s; --moe spec-auto=0: off)\n", names[k].c_str(),
            recs[k].n == 0 ? "never measured on these GPUs: this start measures it" : checked ? "the fastest draft measured, checked against none at this start" : "the fastest measured", said.c_str(), room.c_str());
}

// the request's decode time per token into this start's candidate record (the server, at the end of each request with enough tokens)
// drafting per request (spec-auto-fork.h, spec_req_*): memory only. --moe spec-req=0: every request drafts
static spec_req_ring g_spec_req;
static std::mutex    g_spec_req_mtx;
bool common_spec_req_start_fork(uint32_t n_in, uint32_t n_out_asked, bool * sample) {
    *sample = false;
    const char * o = llama_moe_get_opt("spec-req");
    if ((o && atoi(o) == 0) || !g_spec_auto_picked) { return true; }   // a draft the user asked for by name drafts every request: only the automatic pick is weighed
    std::lock_guard<std::mutex> lk(g_spec_req_mtx);
    std::string why;
    const bool on = spec_req_decide(g_spec_req, n_in, n_out_asked, &why, sample);
    llama_moe_set_opt("draft-req", on ? "1" : "0");   // the target park follows (llama-park-fork.h). shortcut: one flag for all slots, per slot when -np > 1 matters
    LOG_WRN("DECISION draft_request: %u in, %u out asked: runs %s\n", n_in, n_out_asked, why.c_str());
    return on;
}
void common_spec_req_done_fork(bool drafted, uint32_t n_in, uint32_t n_out_asked, uint32_t n_out, double ms_tok) {
    if (!g_spec_auto_picked) { return; }
    std::lock_guard<std::mutex> lk(g_spec_req_mtx);
    int kind = 3;
    const spec_req_rec r = spec_req_add(g_spec_req, drafted, n_in, n_out_asked, n_out, ms_tok, &kind);
    if (kind == 3) { return; }
    LOG_WRN("draft_request done: %u in / %u out (in/out %.1f) %s the draft at %.3f ms a token, median without it in this bracket %.3f (%+.1f%%): %s; kept: %zu winning, %zu losing\n",
            n_in, n_out, (double) n_in / n_out, drafted ? "with" : "without", ms_tok, r.median, r.median > 0.0 ? 100.0 * (r.median - ms_tok) / r.median : 0.0,
            kind == 0 ? "a pace sample" : kind == 1 ? "a winning decision" : kind == -1 ? "a losing decision" : "not judged (no pace yet)", g_spec_req.win.size(), g_spec_req.lose.size());
}

// the picked draft file did not load: the server goes on without it, and the next start takes another candidate first. false: the user named the draft
bool common_spec_auto_failed_fork() {
    if (!g_spec_auto_picked) { return false; }
    llama_state_set(g_spec_auto_key.first.c_str(), g_spec_auto_key.second.c_str(), spec_auto_rec_str({ 1e6, 1 }).c_str());
    g_spec_auto_key = {};
    g_spec_auto_picked = false;
    return true;
}

void common_spec_auto_record_fork(double ms_tok, bool drafted) {
    if (g_spec_auto_key.first.empty() || !(ms_tok > 0)) { return; }
    // a request without the draft: "none" (this start's own key when it picked none; the none key when the picked draft adds no bytes, else not recorded:
    // a file draft's weights sit in the pool and the request is not a none measurement)
    const std::string key = drafted || !g_spec_auto_picked ? g_spec_auto_key.second : g_spec_auto_none;
    if (key.empty()) { return; }
    char b[64] = {0};
    spec_auto_rec r = llama_state_get(g_spec_auto_key.first.c_str(), key.c_str(), b, sizeof b) ? spec_auto_rec_parse(b) : spec_auto_rec{};
    r = spec_auto_rec_add(r, ms_tok);
    llama_state_set(g_spec_auto_key.first.c_str(), key.c_str(), spec_auto_rec_str(r).c_str());
    // the start without a draft: the KV capacity the engine measured at its first prompt (kv-caps, llama-moecache-fork.cpp), the room a draft must leave
    if (!drafted || !g_spec_auto_picked) {
        const char * c = llama_moe_get_opt("kv-caps");
        llama_state_set(g_spec_auto_key.first.c_str(), (key + ".cap").c_str(), c ? c : "nopool");
    }
}

// copies of the text in front of any model draft (MTP, DSpark, DFlash, Eagle, a draft model) and of none, on every model: a round takes a copy when its
// match length says it brings more tokens per time than the draft (spec-arbiter), and the draft otherwise. The user's own n-gram drafter stays as given.
// --moe spec-copy=0: off. --moe spec-auto=0 only stops the automatic pick of a model draft: copies stay on
void common_spec_copies_fork(common_params & params) {
    const char * o = llama_moe_get_opt("spec-copy");
    auto & ts = params.speculative.types;
    const bool own = std::any_of(ts.begin(), ts.end(), [](auto t) {
        return t == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE || t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K || t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V ||
               t == COMMON_SPECULATIVE_TYPE_NGRAM_MOD || t == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE;
    });
    if (params.fork_off || own || (o && atoi(o) == 0)) { return; }
    ts.erase(std::remove(ts.begin(), ts.end(), COMMON_SPECULATIVE_TYPE_NONE), ts.end());
    ts.insert(ts.begin(), COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
    params.speculative.ngram_mod.n_match = 3;
    params.speculative.ngram_mod.n_min   = 1;
    params.speculative.ngram_mod.n_max   = 16;
    if (!llama_moe_get_opt("spec-nprev"))   { llama_moe_set_opt("spec-nprev", "1"); }
    if (!llama_moe_get_opt("spec-arbiter")) { llama_moe_set_opt("spec-arbiter", "1"); }
    LOG_WRN("DECISION spec_copy: copies of up to 16 tokens from the longest earlier match, weighed every round against %s (--moe spec-copy=0: off)\n",
            ts.size() > 1 ? common_speculative_type_to_str(ts.back()).c_str() : "no draft");
}

void common_spec_auto(common_params & params) {
    auto & dft = params.speculative.draft;
    {   // fork: an MTP draft on a model without MTP layers leaves the types here, before the target context (common/spec-mtp-fork.h)
        auto & ts = params.speculative.types;
        const bool mtp_asked = std::find(ts.begin(), ts.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != ts.end();
        int64_t nextn = -1;
        if (mtp_asked && !params.model.path.empty()) {
            gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
            if (gguf_context * g = gguf_init_from_file(params.model.path.c_str(), gp)) {
                const int64_t ka = gguf_find_key(g, "general.architecture");
                const int64_t kn = ka >= 0 ? gguf_find_key(g, (std::string(gguf_get_val_str(g, ka)) + ".nextn_predict_layers").c_str()) : -1;
                nextn = kn < 0 ? 0 : gguf_get_kv_type(g, kn) == GGUF_TYPE_UINT32 ? (int64_t) gguf_get_val_u32(g, kn) : gguf_get_kv_type(g, kn) == GGUF_TYPE_INT32 ? gguf_get_val_i32(g, kn) : -1;   // another type: left to the loader
                gguf_free(g);
            }
        }
        if (nextn >= 0 && common_spec_mtp_drop_fork(mtp_asked, params.speculative.has_dft(), nextn)) {
            LOG_WRN("%s: --spec-type draft-mtp: '%s' has no MTP layers and no draft model is given: serving without the MTP draft\n", __func__, params.model.path.c_str());
            ts.erase(std::remove(ts.begin(), ts.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP), ts.end());
            if (ts.empty()) { ts = { COMMON_SPECULATIVE_TYPE_NONE }; }
        }
    }
    if (std::none_of(params.speculative.types.begin(), params.speculative.types.end(),
                     [](auto t) { return t != COMMON_SPECULATIVE_TYPE_NONE; })) {
        return;
    }
    if (params.speculative.has_dft()) { llama_moe_set_opt("target-file", params.model.path.c_str()); }   // fork: a draft file without a tokenizer reads its target's (llama-model-loader.cpp)
    if (params.speculative.has_dft()) {   // fork: a draft file the card cannot hold beside the target and the expert ring (common_spec_draft_room_fork)
        double d  = (double) common_model_file_size(dft.mparams.path);
        double de = (double) common_model_expert_bytes(dft.mparams.path);
        const char * sc = llama_moe_get_opt("draft-start-check");
        const double most = sc && atoi(sc) == 0 ? 1.0 : 0.35;
        int r = common_spec_draft_room_fork(d, de, g_place_cache_need, g_place_vram_free, g_place_ring_min, most);
        if (r == SPEC_DRAFT_DROP && g_spec_auto_picked) {   // the automatic pick has no room: another draft beside the model may
            std::vector<double> b, be;
            for (const auto & o : g_spec_auto_others) { b.push_back((double) common_model_file_size(o.path)); be.push_back((double) common_model_expert_bytes(o.path)); }
            const int n = common_spec_draft_next_fork(b, be, g_place_cache_need, g_place_vram_free, g_place_ring_min, most);
            if (n >= 0) {
                const auto & o = g_spec_auto_others[n];
                LOG_WRN("DECISION spec_auto: %s (%.2f GiB) in place of '%s' (%.2f GiB), which finds no room on the card\n", o.name.c_str(), b[n] / 1073741824.0, dft.mparams.path.c_str(), d / 1073741824.0);
                auto & ts = params.speculative.types;
                common_spec_drop_drafts_fork(ts, COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, COMMON_SPECULATIVE_TYPE_NONE);
                ts.erase(std::remove(ts.begin(), ts.end(), COMMON_SPECULATIVE_TYPE_NONE), ts.end());
                ts.push_back(o.type);
                dft.mparams = {};
                dft.mparams.path = o.path;
                g_spec_auto_key.second = o.name + "." + common_spec_state_key(params).second.substr(6);
                llama_moe_set_opt("draft-file", o.path.substr(o.path.find_last_of("/\\") + 1).c_str());   // as the server set them for the pick
                if (o.type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP && llama_moe_get_opt("mtp-fold") == nullptr) { llama_moe_set_opt("mtp-fold", "1"); }
                d = b[n]; de = be[n];
                r = common_spec_draft_room_fork(d, de, g_place_cache_need, g_place_vram_free, g_place_ring_min, most);
            }
        }
        if (r != SPEC_DRAFT_CARD) {
            const std::string why = string_format("draft '%s' (%.1f GiB, experts %.1f GiB) does not fit, or takes over 35%% of the experts' room, beside the target (%.1f GiB of non-expert weights, KV and "
                    "compute) and one expert layer's ring (%.2f GiB) in the free VRAM %.1f GiB", dft.mparams.path.c_str(), d / 1073741824.0, de / 1073741824.0,
                    g_place_cache_need / 1073741824.0, g_place_ring_min / 1073741824.0, g_place_vram_free / 1073741824.0);
            if (r == SPEC_DRAFT_EXPS_RAM) {
                LOG_WRN("%s: %s: its experts stay in RAM\n", __func__, why.c_str());
                auto & tbo = dft.tensor_buft_overrides;   // before the list's {nullptr, nullptr} end, which the loader stops at (arg.cpp adds it only to a list it filled)
                tbo.insert(std::find_if(tbo.begin(), tbo.end(), [](const auto & o) { return o.pattern == nullptr; }), llm_ffn_exps_cpu_override());
                if (tbo.back().pattern != nullptr) { tbo.push_back({nullptr, nullptr}); }
            } else {
                LOG_WRN("%s: %s: serving without the draft (--moe draft-start-check=0 loads one that fits)\n", __func__, why.c_str());
                if (!g_spec_auto_key.first.empty()) { g_spec_auto_key.second = "none." + common_spec_state_key(params).second.substr(6); }   // its answers are no record of the draft
                g_spec_auto_picked = false;   // this start runs without a draft: its times are "none"'s
                dft.mparams = {};
                if (!common_spec_drop_drafts_fork(params.speculative.types, COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, COMMON_SPECULATIVE_TYPE_NONE)) { return; }
            }
        }
    }
    size_t vram, vram_max;
    int    n_gpu;
    common_gpu_free(vram, vram_max, n_gpu, params.devices);
    const double ratio = vram ? (double) common_model_file_size(params.model.path) / vram : 1e9;
    const bool mtp_head = std::find(params.speculative.types.begin(), params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    // From depth 0 the first comparison ran while the expert cache refilled after the prompt (Qwen3.8 Flash Next IQ4_XS, 3.6x free VRAM, 12k prompt:
    // depth 1 pinned 57-63 o/s, depth 2 62-68, no draft 56; MiMo-V2.6, 2.8x: +9% with its MTP layers)
    dft.n_start = spec_depth_start_fork(ratio, mtp_head || params.speculative.has_dft());
    // fork: an MTP draft keeps the default cap: the draft then takes the room of the target's bell (common_speculative_impl_draft_mtp) and the server's
    // estimate picks within it. The cap of 2 hid depth 3 and deeper from every model bigger than the VRAM ("--moe spec-depth=3" ran depth 2)
    if (!dft.n_max_user && !mtp_head) {
        // the size guess picks where the depth tuner starts (n_start), not how deep it may look: a cap of 2 for a model bigger than the VRAM hid
        // depths 3 and 4 from Inkling 2 Mini with its DSpark draft on 8 GB (the 8 GB laptop 12k: pinned depth 3 and 4 47.0 o/s, the tuner at 2 44.7)
        dft.n_max = 5;
    }
    {   // fork: a depth the server's tuner measured on these GPUs before is the start (and a reason to load the draft), not the size guess
        const auto key = common_spec_state_key(params);
        char b[32];
        if (llama_state_get(key.first.c_str(), key.second.c_str(), b, sizeof b) && atoi(b) >= 0) {
            dft.n_start = atoi(b);
            if (!dft.n_max_user && !mtp_head) { dft.n_max = std::max(dft.n_max, dft.n_start + 1); }   // room for the tuner to look one step up
            LOG_INF("%s: model %.1fx free VRAM: draft depth starts at %d (measured before, [%s] %s), max %d\n", __func__, ratio, dft.n_start,
                    key.first.c_str(), key.second.c_str(), dft.n_max);
            return;
        }
    }
    LOG_INF("%s: model %.1fx free VRAM: draft depth starts at %d, max %d\n", __func__, ratio, dft.n_start, dft.n_max);
}

// Measured choice between the MoE expert cache and stock placement (the model fitter's layers, no cache), per model,
// GPU set and build, without loading twice: one start runs stock placement, the next runs the cache, each records its prompt
// and generation time per token at exit; then the faster mode is kept (file in the cache dir). The cache is kept only when
// its generation is not slower than stock and its prompt time per token is below LLAMA_MOE_AUTO_PREFILL_SLOWDOWN (2) x stock.
// LLAMA_MOE_AUTO_MODE=stock|cache forces a mode, =retest forgets the decision.
struct moe_auto_rec { bool have = false; double p_ms = -1, g_ms = 0, g_max = 0, p_max = 0; int n = 0; int failed_mib = 0; std::vector<double> pr, gr; double last_p = -1, last_g = -1; }; // fastest and slowest per-token times seen (the spread is the noise), n: recorded runs; p_ms < 0: no prompt of real size measured yet; failed_mib: free VRAM (MiB) when it could not start (out of memory)
static std::string g_moe_auto_file;  // decision file of this run (empty: auto choice not involved)
static double g_moe_auto_np = 0, g_moe_auto_ng = 600; // the request profile of the decision, for the one made when this run is recorded
static std::string g_moe_auto_mode;  // mode this run explores: "stock" or "cache" (empty: decided already)
static bool g_moe_auto_user_ts = false;   // the user gave a layer split (-ts): a start failure then says nothing about the placement and is not recorded
static size_t      g_moe_auto_vram_free = 0; // free VRAM when this run chose its placement
static bool        g_moe_place_stock = false; // the placement ran stock: no expert cache, so no RAM pool owns the experts (common_auto_pin)

// The placement records live in the engine's state file (llama_state_*, one INI section per model):
//   [<model file> <bytes>]  place.g<gpus>x<GiB of the largest GPU>g.v2.stock|cache = <ms/prompt token> <ms/generated token> <runs>  and  .decided
//   with --moe tensor-file: [<model file> <bytes>+<side file>:<bytes>...], the side files' weights are another footprint (llama-sidefile-fork.h)
// moe_auto_path() returns "<section>\x1f<key prefix>"; the same section is handed to the engine for its own keys (hot experts, tuner)
static std::string moe_auto_path(const common_params & params, size_t model_size, int n_gpu, size_t vram_max) {
    std::string name = params.model.path;
    const size_t sl = name.find_last_of("/\\");
    if (sl != std::string::npos) { name = name.substr(sl + 1); }
    std::vector<std::pair<std::string, size_t>> sides;
    if (const char * tf = llama_moe_get_opt("tensor-file")) {
        for (const std::string & p : llama_side_paths_fork(tf)) {
            std::error_code ec;
            const size_t sz = (size_t) std::filesystem::file_size(p, ec);
            sides.push_back({ p, ec ? 0 : sz });
        }
    }
    const std::string section = llama_state_section_fork(name, model_size, sides);
    llama_state_set_model(section.c_str());
    const std::string place = "place.g" + std::to_string(n_gpu) + "." + (g_gpu_id.empty() ? std::to_string(((g_gpu_total_max ? g_gpu_total_max : vram_max) + ((size_t) 1 << 29)) >> 30) + "g" : g_gpu_id) + ".v3";
    llama_state_set_place(place.c_str());   // the engine keeps the seen link bandwidth under it
    return section + "\x1f" + place; // v1: the placement rule's epoch, not the build, so a new release does not re-measure (LLAMA_MOE_AUTO_MODE=retest forgets)
}

static void moe_auto_split(const std::string & path, std::string & section, std::string & prefix) {
    const size_t p = path.find('\x1f');
    section = path.substr(0, p);
    prefix  = p == std::string::npos ? "" : path.substr(p + 1);
}

// per-token times of the last runs of a placement (oldest first, at most 9) are kept next to the record: the value a decision uses is their median once there are
// three (fewer: the fastest, so a cold first run never decides), the slowest is the noise, the last one shows drift
static void moe_auto_refresh(moe_auto_rec & r) {
    auto med_or_min = [](const std::vector<double> & v) {
        std::vector<double> t = v;
        std::sort(t.begin(), t.end());
        return t.size() >= 3 ? t[t.size()/2] : t.front();
    };
    if (!r.gr.empty()) {
        r.g_ms = med_or_min(r.gr);
        r.g_max = *std::max_element(r.gr.begin(), r.gr.end());
        r.last_g = r.gr.back();
    }
    if (!r.pr.empty()) {
        r.p_ms = med_or_min(r.pr);
        r.p_max = *std::max_element(r.pr.begin(), r.pr.end());
        r.last_p = r.pr.back();
    }
}

static std::vector<double> moe_auto_parse_list(const char * s) {
    std::vector<double> v;
    char * end = nullptr;
    for (double x = strtod(s, &end); end != s; x = strtod(s, &end)) { v.push_back(x); s = end; }
    return v;
}

static std::string moe_auto_list(const std::vector<double> & v) {
    std::string o;
    for (size_t i = 0; i < v.size(); ++i) { o += string_format(i ? " %.4f" : "%.4f", v[i]); }
    return o;
}

static void moe_auto_read(const std::string & path, moe_auto_rec & st, moe_auto_rec & ca, std::string & decided) {
    std::string section, prefix;
    moe_auto_split(path, section, prefix);
    char buf[128];
    for (moe_auto_rec * r : { &st, &ca }) {
        if (llama_state_get(section.c_str(), (prefix + (r == &st ? ".stock" : ".cache")).c_str(), buf, sizeof buf)) {
            r->have = sscanf(buf, "%lf %lf %d %lf %lf %d", &r->p_ms, &r->g_ms, &r->n, &r->g_max, &r->p_max, &r->failed_mib) >= 3;
            r->failed_mib = 0;   // old marks are ignored (see moe_auto_mark_failed)
            if (r->have && r->g_max < r->g_ms) { r->g_max = r->g_ms; }
            if (r->have && r->p_max < r->p_ms) { r->p_max = r->p_ms; }
            char lb[160];
            const std::string base = prefix + (r == &st ? ".stock" : ".cache");
            if (r->have && llama_state_get(section.c_str(), (base + ".g").c_str(), lb, sizeof lb)) { r->gr = moe_auto_parse_list(lb); }
            if (r->have && llama_state_get(section.c_str(), (base + ".p").c_str(), lb, sizeof lb)) { r->pr = moe_auto_parse_list(lb); }
            moe_auto_refresh(*r);
        }
    }
    if (llama_state_get(section.c_str(), (prefix + ".decided").c_str(), buf, sizeof buf)) { decided = buf; }
}

static void moe_auto_write(const std::string & path, const moe_auto_rec & st, const moe_auto_rec & ca, const std::string & decided) {
    // ini-fix: placement records are not written: the placement is a static rule and nothing decides from them any more
    if (true) { (void) path; (void) st; (void) ca; (void) decided; return; }
    std::string section, prefix;
    moe_auto_split(path, section, prefix);
    auto put = [&](const char * k, const moe_auto_rec & r) {
        if (r.have || r.failed_mib) { llama_state_set(section.c_str(), (prefix + k).c_str(), string_format("%.4f %.4f %d %.4f %.4f %d", r.p_ms, r.g_ms, r.n, r.g_max, r.p_max, r.failed_mib).c_str()); } // p_ms -1: unknown
    };
    put(".stock", st);
    put(".cache", ca);
    for (const auto & kr : { std::make_pair(".stock", &st), std::make_pair(".cache", &ca) }) {
        if (!kr.second->gr.empty()) { llama_state_set(section.c_str(), (prefix + kr.first + ".g").c_str(), moe_auto_list(kr.second->gr).c_str()); }
        if (!kr.second->pr.empty()) { llama_state_set(section.c_str(), (prefix + kr.first + ".p").c_str(), moe_auto_list(kr.second->pr).c_str()); }
    }
    if (!decided.empty()) { llama_state_set(section.c_str(), (prefix + ".decided").c_str(), decided.c_str()); }
}

// the process could not start with the placement it was measuring (out of memory): record it with the free VRAM it saw, the other placement is used from the next start
// on (until that much more VRAM is free than at the failure, e.g. another program that held it has gone)
static bool g_opoff_oom_fork = false;   // a GPU run stopped because op offload's weight copies do not fit (common_init_result)

static void moe_auto_mark_failed() {
    // No stored "this placement failed" verdicts: a PIN_STALL exit, an assert from a bug under test or a killed run counted as "the cache could not start with this much
    // free VRAM", and the next start of MiMo silently took stock placement. Every start decides from what is true now (the static rule); nothing is written, nothing is read back.
    return;
    if (g_moe_auto_mode.empty()) {
        return;
    }
    if (g_moe_auto_user_ts) {
        // With an explicit -ts the layer fit is skipped ("tensor_split already set by user, abort"), the experts stay on the GPUs and the start fails for lack of
        // VRAM whichever placement was chosen. Recording that made the tuner pick the stock placement for MiMo from then on (decode 14 t/s instead of 26).
        LOG_WRN("%s: the start failed with a layer split given by the user (-ts): not recorded as a failed placement\n", __func__);
        g_moe_auto_mode.clear();
        return;
    }
    moe_auto_rec st, ca;
    std::string decided;
    moe_auto_read(g_moe_auto_file, st, ca, decided);
    (g_moe_auto_mode == "stock" ? st : ca).failed_mib = std::max<int>(1, (int) (g_moe_auto_vram_free >> 20));
    moe_auto_write(g_moe_auto_file, st, ca, decided);
    LOG_ERR("%s: MoE placement: %s could not start with %.1f GiB of free VRAM, the other placement is used from the next start\n", __func__,
        g_moe_auto_mode.c_str(), g_moe_auto_vram_free / 1073741824.0);
    g_moe_auto_mode.clear();
}

// A CUDA out-of-memory is a GGML_ABORT, not an exception: the process dies and none of the failure handling above ran, so the next start chose the same placement and
// died the same way, for ever (RTX 4060 Laptop 8 GB, Qwen3.6-35B, b12686: three starts in a row, "CUDA error: out of memory" right after "MoE expert cache enabled").
// The abort callback records the failed placement with the free VRAM it saw (the other placement is used from the next start on), then the abort goes on.
static uint32_t g_moe_auto_ub_auto = 0;   // the micro-batch maximum we chose ourselves (0: the user's -ub or none): what a startup out-of-memory halves

// a CUDA out-of-memory while the server is still starting (the compute graph of a big micro-batch on a small card) is a GGML_ABORT: no exception, no retry.
// Restart this process with half the micro-batch (LLAMA_FORK_UB_CAP, read where the micro-batch is chosen) instead of dying, down to 512; the placement that
// failed is recorded first, so a later start with a different free VRAM does not repeat it. The user's own -ub is never changed.
// the last error line ggml logged before an abort: ggml-cuda's abort message is only "CUDA error", its cause ("out of memory", "unspecified launch failure")
// is the error line before it. Without it every CUDA fault restarted the server as an OOM and hid the fault (p1t Xid 31).
static ggml_log_callback g_moe_log_prev = nullptr;
static void *            g_moe_log_prev_ud = nullptr;
static bool              g_moe_log_on = false;
static char              g_moe_last_err[512] = "";
static void moe_auto_log_cb(enum ggml_log_level level, const char * text, void * ud) {
    if (level == GGML_LOG_LEVEL_ERROR && text && strstr(text, "error:")) { snprintf(g_moe_last_err, sizeof(g_moe_last_err), "%s", text); }
    if (g_moe_log_prev) { g_moe_log_prev(level, text, g_moe_log_prev_ud); } else { fputs(text, stderr); }
    (void) ud;
}
static void moe_auto_abort_cb(const char * msg) {
    // the log writes on a worker thread: lines still queued die with the process (bug-log 52, ds4 nodsplit: ggml_cuda_error's device, function and statement
    // lines never reached the server log, only "CUDA error"). The flush drains the queue up to here (and the log goes on for the lines below)
    common_log_flush(common_log_main());
    ggml_log_callback cur = nullptr; void * cur_ud = nullptr;
    ggml_log_get(&cur, &cur_ud);
    const bool err_known = g_moe_log_on && cur == moe_auto_log_cb && g_moe_last_err[0] != 0;   // a later log_set replaced the wrapper: cause unknown, the old rule
    const bool cuda = msg && strstr(msg, "CUDA error");
    const bool oom = msg && (strstr(msg, "out of memory") || (cuda && (!err_known || strstr(g_moe_last_err, "out of memory"))));
    if (msg) { fprintf(stderr, "%s\n", msg); fflush(stderr); }   // the callback replaces ggml's own print: without this a failed start is silent
    if (!oom) {
        if (cuda) { fprintf(stderr, "fork: CUDA fault, not an out-of-memory: no restart (%s)\n", g_moe_last_err); fflush(stderr); }
        return;
    }
    moe_auto_mark_failed();
    const char * tries = getenv("LLAMA_FORK_RETRY");
    const int    n_try = tries ? atoi(tries) : 0;
    if (g_moe_auto_ub_auto <= 512 || n_try >= 4) { return; }
    const std::string cap = std::to_string(g_moe_auto_ub_auto / 2), nt = std::to_string(n_try + 1);
    fprintf(stderr, "fork: out of memory while starting with micro-batch %u: restarting with %s\n", g_moe_auto_ub_auto, cap.c_str());
    fflush(stderr);
#if defined(_WIN32)
    _putenv_s("LLAMA_FORK_UB_CAP", cap.c_str());
    _putenv_s("LLAMA_FORK_RETRY", nt.c_str());
    STARTUPINFOW si = {}; si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    std::wstring cmd = GetCommandLineW();
    if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD code = 1; GetExitCodeProcess(pi.hProcess, &code);
        ExitProcess(code);
    }
#else
    setenv("LLAMA_FORK_UB_CAP", cap.c_str(), 1);
    setenv("LLAMA_FORK_RETRY", nt.c_str(), 1);
    std::vector<std::string> args;
    { std::ifstream f("/proc/self/cmdline", std::ios::binary); std::string a; while (std::getline(f, a, '\0')) { args.push_back(a); } }
    char exe[4096]; const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0 && !args.empty()) {
        exe[n] = 0;
        std::vector<char *> av; for (auto & a : args) { av.push_back(a.data()); } av.push_back(nullptr);
        execv(exe, av.data());
    }
#endif
}

// typical agentic coding turn when the command line says nothing (server, chat): the system prompt and tool definitions come from
// the KV cache, so a turn adds ~6000 new prompt tokens (tool output, file contents) and generates ~600 (edits, tool calls)
static double moe_auto_est_prompt(const common_params & params) {
    return params.prompt.empty() ? 6000.0 : std::max(1.0, params.prompt.size() / 4.0);
}

static double moe_auto_est_gen(const common_params & params) {
    return params.n_predict > 0 ? params.n_predict : 600.0;
}

// expected time of one request: cache wins when the generation it saves outweighs the prompt time it costs; prompt tokens are
// estimated from the -p text (4 chars/token) and -n, else the agentic coding turn above, so a prompt of several thousand
// tokens with a short answer picks stock and a short prompt with a long answer picks the cache
// the prompt cost per token is only comparable once both placements measured a real prompt: a few tokens time the fixed setup cost,
// and scaled to a server-sized prompt that picked stock for a cache that prefills 10x faster. Until then the prompt term drops out.
static bool moe_auto_p_known(const moe_auto_rec & st, const moe_auto_rec & ca) { return st.p_ms >= 0 && ca.p_ms >= 0; }

// The decision is made again on every start from everything recorded, so it can change its mind. Per placement the fastest per-token times
// seen are kept (a cold run never decides) and the slowest too: their spread is the noise of that placement. A gap smaller than the noise
// (at least 5%, and the 10% a single run is assumed to scatter by) keeps the previous decision, a clear gap changes it.
static double moe_auto_cost(const moe_auto_rec & r, double np, double ng, bool p_known) { return (p_known ? np * r.p_ms : 0.0) + ng * r.g_ms; }

static double moe_auto_noise(const moe_auto_rec & r) {
    return r.n >= 2 && r.g_ms > 0 ? std::min(0.25, (r.g_max - r.g_ms) / r.g_ms) : 0.10;
}

// relative gap between the placements' request costs (positive: the cache is faster) and the noise bar it has to beat
static double moe_auto_gap(const moe_auto_rec & st, const moe_auto_rec & ca, double np, double ng, double & bar) {
    const bool pk = moe_auto_p_known(st, ca);
    const double c = moe_auto_cost(ca, np, ng, pk), s = moe_auto_cost(st, np, ng, pk);
    bar = std::max(0.05, std::max(moe_auto_noise(st), moe_auto_noise(ca)));
    return (s - c) / std::max(1e-9, std::min(c, s));
}

static std::string moe_auto_choose(const moe_auto_rec & st, const moe_auto_rec & ca, double np, double ng, const std::string & prev) {
    double bar = 0;
    const double gap = moe_auto_gap(st, ca, np, ng, bar);
    if ((prev == "cache" || prev == "stock") && std::fabs(gap) <= bar) { return prev; }
    return gap >= 0 ? "cache" : "stock";
}

// the placement that is faster at one phase, "prefill" (p_ms) or generation (g_ms); a gap inside the noise keeps prev
static std::string moe_auto_pick(const moe_auto_rec & st, const moe_auto_rec & ca, bool gen, const std::string & prev) {
    if (!gen && !moe_auto_p_known(st, ca)) { return prev; }
    const double s = gen ? st.g_ms : st.p_ms, c = gen ? ca.g_ms : ca.p_ms;
    const double bar = std::max(0.05, std::max(moe_auto_noise(st), moe_auto_noise(ca)));
    const double gap = (s - c) / std::max(1e-9, std::min(s, c));
    if ((prev == "cache" || prev == "stock") && std::fabs(gap) <= bar) { return prev; }
    return gap >= 0 ? "cache" : "stock";
}

// each recorded run refreshes the two picks (better prefill, better generation); they only set where the next start begins, every run
// then measures and decides again
static void moe_auto_store_picks(const std::string & path, const moe_auto_rec & st, const moe_auto_rec & ca) {
    if (true) { (void) path; (void) st; (void) ca; return; }   // ini-fix: see moe_auto_write
    std::string sec, pre; moe_auto_split(path, sec, pre);
    char b[16] = {0};
    for (int gen = 0; gen < 2; ++gen) {
        const std::string key = pre + (gen ? ".pick_g" : ".pick_p");
        const std::string prev = llama_state_get(sec.c_str(), key.c_str(), b, sizeof b) ? b : "";
        const std::string pick = moe_auto_pick(st, ca, gen, prev);
        if (!pick.empty()) { llama_state_set(sec.c_str(), key.c_str(), pick.c_str()); }
    }
}

static std::string moe_auto_decide_for(const moe_auto_rec & st, const moe_auto_rec & ca, const common_params & params, const std::string & path, const std::string & prev) {
    const double np = moe_auto_p_known(st, ca) ? moe_auto_est_prompt(params) : 0.0;
    const double ng = moe_auto_est_gen(params);
    std::string mode = moe_auto_choose(st, ca, np, ng, prev);
    {   // the recorded picks: where the two differ, the request decides which one counts (generation-heavy: generation over 10% longer than the prompt)
        std::string sec, pre; moe_auto_split(path, sec, pre);
        char b[16] = {0}, c[16] = {0};
        const bool hp = llama_state_get(sec.c_str(), (pre + ".pick_p").c_str(), b, sizeof b);
        const bool hg = llama_state_get(sec.c_str(), (pre + ".pick_g").c_str(), c, sizeof c);
        if (hp && hg) {
            const bool gen_heavy = ng * st.g_ms > 1.1 * np * std::max(0.0, st.p_ms);
            mode = strcmp(b, c) == 0 ? b : gen_heavy ? c : b;
            LOG_INF("%s: MoE placement: picks: prefill %s, generation %s; this request is %s-heavy -> %s\n", __func__, b, c, gen_heavy ? "generation" : "prefill", mode.c_str());
        }
    }
    // switchover: the prompt length below which the cache wins for this many generated tokens
    const double dp = ca.p_ms - st.p_ms, dg = st.g_ms - ca.g_ms;
    const double breakeven = !moe_auto_p_known(st, ca) || dp <= 0 ? INFINITY : dg <= 0 ? 0.0 : ng * dg / dp;
    LOG_INF("%s: MoE placement: request ~%.0f prompt + %.0f generated tokens; the cache wins for prompts under ~%.0f tokens at that answer length\n",
        __func__, np, ng, breakeven);
    return mode;
}

// one run of each placement decides when the CACHE wins by more than the noise; otherwise a second run of each is taken. The cache is never rejected on one run:
// its first run starts with no learned hot experts (IQ3_S on 2x RTX 3090: 33-40 t/s cold, 53 t/s warm) and a decision "stock" is never revisited, so a cold first
// trial would lock the model to stock speed for good
static bool moe_auto_clear_gap(const moe_auto_rec & st, const moe_auto_rec & ca, const common_params & params) {
    double bar = 0;
    const double np = moe_auto_p_known(st, ca) ? moe_auto_est_prompt(params) : 0.0;
    return moe_auto_gap(st, ca, np, moe_auto_est_gen(params), bar) > bar;
}

// -at off or --moe autotune=0: the kill switch for everything the engine tunes or measures by itself
bool common_autotune_on(const common_params & params) {
    return params.autotune;
}

// The context of a run without -c: the largest one that leaves the expert cache most of its VRAM (fork/docs/kv-fit.md, "What fits means"). The KV and the context-scaled
// graph buffers (attention mask, the indexer's score tensors of the sparse-attention models: GLM 73 KB per context token at a 2048 micro-batch, 7x its KV) are probed as
// ONE slope: two no_alloc contexts at 8192 and 32768 cells (micro-batch 2048, the size a prompt pass takes) give per card the bytes per cell; the cache VRAM left at 8192 cells
// may lose AUTO_CTX_SHARE of itself to a longer context. c = 8192 + share * cache0 / slope, the smallest over the cards, rounded down to 256, between 8192 and the model's maximum.
// Returns 0 when the probe fails (the caller keeps the fork's old default).
void common_fit_last_dry_run_times(double & t_model, double & t_ctx);   // common/fit.cpp: the split of the last dry run

static double g_dense_kv_tok_fork = 0.0;   // bytes of KV a token takes, all layers together (common_auto_ctx's dry runs); 0: not known
static bool g_dense_kv_short_fork = false;   // the KV of the model's longest context does not fit beside it in q4_0 (dense_kv_short)
static uint32_t common_auto_ctx(common_params & params) {
    const double   AUTO_CTX_SHARE = 1.0;   // the cards' whole cache VRAM: the limit is the model's max or what the VRAM holds, no share; the KV grows into it only as the context does (kv-tail)
    const uint32_t C1 = 8192, C2 = 32768;
    std::vector<int64_t> s1, s2, cache0;
    std::vector<dense_kv_card> per;
    uint32_t trained = 0;
    g_dense_kv_short_fork = false;
    for (int i : { 0, 1 }) {
        auto mp = common_model_params_to_llama(params);
        auto cp = common_context_params_to_llama(params);
        cp.n_ctx    = i == 0 ? C1 : C2;
        cp.n_ubatch = 2048;
        cp.n_batch  = std::max<uint32_t>(cp.n_batch, 2048);
        std::vector<ggml_backend_dev_t> devs;
        uint32_t ngl = 0, nskip = 0, nctx = 0, nexp = 0;
        try {
            const auto dmd = common_get_device_memory_data(params.model.get_paths(), &mp, &cp, devs, ngl, nskip, nctx, nexp, nullptr, GGML_LOG_LEVEL_ERROR);
            double t_model = 0, t_ctx = 0;
            common_fit_last_dry_run_times(t_model, t_ctx);
            LOG_INF("%s: dry run at %u cells: model %.2f s, context %.2f s\n", __func__, cp.n_ctx, t_model, t_ctx);
            trained = nctx;
            for (size_t d = 0; d < devs.size() && d < dmd.size(); ++d) {   // the last entry of dmd is the host
                const int64_t target = d < params.fit_params_target.size() ? (int64_t) params.fit_params_target[d] : 0;
                (i == 0 ? s1 : s2).push_back((int64_t) (dmd[d].context + dmd[d].compute));
                if (i == 0) { per.push_back({ 0.0, -(double) dmd[d].context, -(double) dmd[d].compute }); } else if (d < per.size()) { per[d].kv += (double) dmd[d].context; per[d].graph += (double) dmd[d].compute; }
                if (i == 0) { cache0.push_back(std::max<int64_t>(0, dmd[d].free - (int64_t) (dmd[d].model + dmd[d].context + dmd[d].compute) - target)); }
            }
        } catch (const std::exception & e) {
            LOG_WRN("%s: auto context probe failed (%s), the default context is used\n", __func__, e.what());
            return 0;
        }
    }
    if (s1.empty() || s1.size() != s2.size() || trained == 0) {
        LOG_WRN("%s: auto context probe gave no usable result (cards %zu/%zu, model max %u), the default context is used\n", __func__, s1.size(), s2.size(), trained);
        return 0;
    }
    for (size_t d = 0; d < per.size(); ++d) { per[d] = { (double) cache0[d], per[d].kv / (C2 - C1), per[d].graph / (C2 - C1) }; }
    g_dense_kv_short_fork = dense_kv_short(per, C1, trained);
    g_dense_kv_tok_fork = 0.0;
    for (const auto & p : per) { g_dense_kv_tok_fork += p.kv; }
    double c = (double) trained;
    for (size_t d = 0; d < s1.size(); ++d) {
        const double slope = (double) (s2[d] - s1[d]) / (double) (C2 - C1);   // bytes per cell on this card
        if (slope <= 0.0) { continue; }
        c = std::min(c, (double) C1 + AUTO_CTX_SHARE * (double) cache0[d] / slope);
    }
    uint32_t ctx = (uint32_t) std::min<double>(c, (double) trained);
    ctx = std::max<uint32_t>(C1, ctx / 256 * 256);
    if (params.ctx_cap > 0 && params.ctx_cap < ctx) {   // -ccap: the user's cap on what the memory would allow
        LOG_INF("%s: -ccap %u cuts the automatic context %u\n", __func__, params.ctx_cap, ctx);
        ctx = std::max<uint32_t>(C1, params.ctx_cap / 256 * 256);
    }
    ctx = std::min(ctx, trained);   // the floor C1 above can pass a small model maximum (OLMoE 4096: the log said 8192)
    LOG_INF("%s: no -c: context %u tokens = min(model max %u, the size where the KV and the context-scaled graph buffers fill %.0f%% of the expert cache VRAM)\n", __func__, ctx, trained, 100 * AUTO_CTX_SHARE);
    return ctx;
}

// -ub from the request and the card, no VRAM tiers: the compute buffer of a ubatch is probed (no_alloc, per candidate) and what it
// takes from the expert cache is weighed against the prefill time it saves.
//   time per request, in decode-token units:  np / (PP_PER_TG * (ub/512)^PP_EXP)  +  ng * (1 + extra / cache_vram)
// extra = compute buffer of this ubatch minus that of 512, cache_vram = VRAM left for cache slots; the decode loss is taken as
// the share of cache slots lost. Constants measured: prefill grows with ub^0.6 (2.3x for 4x on a 16 GB card with experts in RAM,
// 1.8x on 2x RTX 3090 and on OLMoE) and is ~11x the decode rate; np / ng are the request profile (-p / -n, else the agentic estimate).
// What the model below stands for (measured GLM-5.3-Flash 3.0-bit pinned, 12k prompt, 2x RTX 3090, -ub 1024/2048/4096 = 177/275/370 t/s):
// one pass over a prompt chunk costs a fixed part a (uploading the experts the chunk uses, 4.1 s here) plus b per token (GPU compute, 1.7 ms here), so
//   pass time = a + ub * b,   prompt speed = ub / (a + ub * b),   upper limit 1/b (about 590 t/s here), 455 t/s at ub 8192, 490 at 12288.
// The ub^0.5-0.6 used below is that curve over 512..2048; it flattens further up. A bigger ubatch costs compute buffer VRAM, which the cache then lacks
// (decode -3% per doubling here), so the best ubatch is the one where the saved upload time per prompt stops paying for it: it depends on the link speed
// (a), the GPU (b) and the prompt length n: with passes = ceil(n / ub_max) equal chunks of n / passes tokens the last pass is never a nearly empty one that
// pays a whole upload. A slow link (PCIe 3.0, x4) raises a and moves the optimum up; a fast GPU lowers b and does the same.
static uint32_t common_auto_ubatch(common_params & params) {
    // pass time a + ub*b gives prompt speed ~ ub / (A + ub) with A = a / b (about 2400 tokens on GLM-5.3-Flash / 2x RTX 3090: 177/275/370 t/s at 1k/2k/4k)
    const double PP_A = 2400.0, PP_PER_TG = 11.0;
    // a candidate whose extra compute buffer would take more than this share of the VRAM the cache has is never offered: it ends in CUDA out of memory
    // (full GLM at -ub 8192 and 12288 on the 24 GB x4 card) or in a cache too small to decode from
    const double MAX_CACHE_SHARE = 0.75;
    // decode time lost per share of the cache VRAM the extra buffer takes: measured far below 1 (Qwen3-235B: ub 256 -> 2048 took 5.6 of 15 GiB and decode stayed 64.0 -> 64.0 t/s;
    // GLM about -3% per doubling), the old 1.0 kept a 13k-token prompt at 53 passes (941 t/s against stock 1206, 1368 at ub 2048)
    const double DEC_LOSS = 0.1;
    // candidates are computed, not a fixed ladder: from the largest batch the cache path takes (max-batch: below it a batch never streams) doubling up to 12288
    const char * mbo = llama_moe_get_opt("max-batch");
    const uint32_t mb = std::max<uint32_t>(8, mbo ? (uint32_t) atoi(mbo) : 31);
    std::vector<uint32_t> cand;
    for (uint32_t ub = mb + 1; ub < 12288; ub *= 2) { cand.push_back(ub); }
    cand.push_back(12288);
    const uint32_t LO = cand[0], MID = 2048;   // probe the smallest candidate and 2048, extrapolate the rest (the buffer is ~linear in ub)
    const uint32_t SAFE = 512;                 // what a failed probe keeps
    const int NC = (int) cand.size();
    std::vector<size_t> compute(2, 0);
    int64_t cache_vram = 0;
    for (int i : { 0, 1 }) {
        auto mp = common_model_params_to_llama(params);
        auto cp = common_context_params_to_llama(params);
        const uint32_t pu = i == 0 ? LO : MID;
        cp.n_ubatch = pu;
        cp.n_batch  = std::max(cp.n_batch, pu);
        std::vector<ggml_backend_dev_t> devs;
        uint32_t ngl = 0, nskip = 0, nctx = 0, nexp = 0;
        size_t sum = 0;
        try {
            const auto dmd = common_get_device_memory_data(params.model.get_paths(), &mp, &cp, devs, ngl, nskip, nctx, nexp, nullptr, GGML_LOG_LEVEL_ERROR);
            for (size_t d = 0; d < devs.size() && d < dmd.size(); ++d) {   // the last entry of dmd is the host
                sum += dmd[d].compute;
                if (i == 0) {
                    const int64_t target = d < params.fit_params_target.size() ? (int64_t) params.fit_params_target[d] : 0;
                    cache_vram += std::max<int64_t>(0, dmd[d].free - (int64_t) (dmd[d].model + dmd[d].context + dmd[d].compute) - target);
                }
            }
        } catch (const std::exception & e) {
            COM_DBG("ubatch probe failed (%s), keeping %u\n", e.what(), SAFE);
            return SAFE;
        }
        compute[i] = sum;
    }
    if (cache_vram <= 0 || compute[1] <= compute[0]) {
        return SAFE;
    }
    const double np = moe_auto_est_prompt(params), ng = moe_auto_est_gen(params);
    uint32_t best = SAFE;
    double t_best = 1e300;
    for (int ci = 0; ci < NC; ++ci) {
        const uint32_t ub = cand[ci];
        const double extra = (double) (compute[1] - compute[0]) * (ub - LO) / (double) (MID - LO);
        if (extra > MAX_CACHE_SHARE * (double) cache_vram) {
            COM_DBG("ubatch %u: extra buffer %.2f GiB exceeds %.0f%% of the %.1f GiB cache VRAM, not offered\n", ub, extra / 1073741824.0, 100 * MAX_CACHE_SHARE, cache_vram / 1073741824.0);
            continue;
        }
        const double t = np / (PP_PER_TG * (ub / (PP_A + ub)) / (LO / (PP_A + LO))) + ng * (1.0 + DEC_LOSS * extra / (double) cache_vram);
        COM_DBG("ubatch %u: extra buffer %.2f GiB of %.1f GiB cache VRAM, est. %.0f decode-token units\n", ub, extra / 1073741824.0, cache_vram / 1073741824.0, t);
        if (t < t_best) { t_best = t; best = ub; }
    }
    LOG_INF("%s: ubatch %u (request ~%.0f prompt + %.0f generated tokens, compute buffer %.2f -> %.2f GiB at %u -> %u probed, rest extrapolated, %.1f GiB left for the cache)\n", __func__,
        best, np, ng, compute[0] / 1073741824.0, compute[1] / 1073741824.0, LO, MID, cache_vram / 1073741824.0);
    return best;
}

// The micro-batch of a MoE model that fits the free VRAM: the expert placement code returns early for it, so no chooser ran and the stock 512 stayed (Qwen3.6-35B, 12k prompt,
// 2x RTX 3090, -ub 512/1024/2048/4096/8192 = 5591/6830/7335/7302/7301 prompt tokens/s, decode unchanged; 128k prompt 512 -> 1024: +17%). There is no cache to compete
// with for VRAM and a short prompt only fills as many tokens as it has, so a bigger maximum costs nothing but the compute buffer. Same rule as the cache path: the maximum is the
// context capped at 16384 (the gains flatten from 8192, and a pass as long as a big context makes some attention masks grow with its square), halved while the compute buffer
// of that size would take more than half of the VRAM the weights and the context leave free on the cards. Never below the stock 512.
// experts_in_ram: the model is past the free VRAM and its experts run from RAM (stock placement), so only the rest of the weights sits beside the compute
// buffer. Counted with the whole model, every size failed and the pass stayed at 512 tokens: each pass then uploads every expert the scheduler offloads
// (GLM 3.0-bit, Vulkan on two 3090s, 12k prompt: 24 passes, the two-card machine)
static uint32_t common_fits_ubatch(common_params & params, bool experts_in_ram = false) {
    const uint32_t SAFE = 512;
    uint32_t top = 16384;
    // fork: without -c the probe ran at the trained context (Inkling 2: 1M cells, its full-attention KV left no room: passes of 512 where 8192 fit at the
    // 29.7k context the server then used); it probes at the context the server will get
    const uint32_t n_ctx = params.n_ctx > 0 ? params.n_ctx : common_auto_ctx(params);
    if (n_ctx > 0) { top = std::min<uint32_t>(top, std::max<uint32_t>(SAFE, n_ctx)); }
    std::vector<llama_model_tensor_buft_override> tbo;
    if (experts_in_ram) {
        for (const auto & o : params.tensor_buft_overrides) { if (o.pattern) { tbo.push_back(o); } }
        tbo.push_back(llm_ffn_exps_cpu_override());
        tbo.push_back({ nullptr, nullptr });
    }
    for (uint32_t ub = top; ub > SAFE; ub /= 2) {
        auto mp = common_model_params_to_llama(params);
        if (experts_in_ram) { mp.tensor_buft_overrides = tbo.data(); }
        auto cp = common_context_params_to_llama(params);
        if (n_ctx > 0) { cp.n_ctx = n_ctx; }
        cp.n_ubatch = ub;
        cp.n_batch  = std::max(cp.n_batch, ub);
        std::vector<ggml_backend_dev_t> devs;
        uint32_t ngl = 0, nskip = 0, nctx = 0, nexp = 0;
        try {
            const auto dmd = common_get_device_memory_data(params.model.get_paths(), &mp, &cp, devs, ngl, nskip, nctx, nexp, nullptr, GGML_LOG_LEVEL_ERROR);
            // every card on its own: an empty card's free VRAM (-ts 1,0) cannot hold the other card's compute buffer
            bool fits = true;
            for (size_t d = 0; d < devs.size() && d < dmd.size(); ++d) {   // the last entry of dmd is the host
                const int64_t left = (int64_t) dmd[d].free - (int64_t) (dmd[d].model + dmd[d].context);
                if (left <= 0 || (int64_t) dmd[d].compute * 2 > left) { fits = false; break; }
            }
            if (fits) { return ub; }
        } catch (const std::exception & e) {
            COM_DBG("ubatch probe failed (%s), keeping %u\n", e.what(), SAFE);
            return SAFE;
        }
    }
    return SAFE;
}

LLAMA_API void llama_moe_early_bench_fork(const char * model_path);   // llama-moecache-fork.cpp (no shared header)
LLAMA_API double llama_moe_ram_read_gbs_fork(void);
LLAMA_API size_t llama_moe_cache_vram_margin_fork(ggml_backend_dev_t dev);   // what the pool keeps free on a card for the backend
LLAMA_API double llama_moe_vram_gbs_fork(ggml_backend_dev_t d);
LLAMA_API double llama_moe_link_gbs_fork(ggml_backend_dev_t d);
LLAMA_API double llama_gpu_res_us_fork(ggml_backend_dev_t d);   // src/llama-gpu-probe-fork.cpp: a card's result latency (us), 0 = not measured yet
LLAMA_API double llama_gpu_rate_fork(ggml_backend_dev_t d);     // src/llama-gpu-probe-fork.cpp: a card's compute rate (weight bytes x tokens / s), 0 = not measured yet
static void decide_fork(const char * name, const std::string & value, const std::string & why) { llama_moe_decision_fork(name, value.c_str(), why.c_str()); }
// the compute rate of every counted card, measured once a start (a power limit shows in it) and kept for the load's own probe
static std::vector<double> common_card_rates_fork() {
    std::vector<double> r;
    std::string s;
    for (ggml_backend_dev_t d : g_gpu_used) { r.push_back(llama_gpu_rate_fork(d)); s += string_format("%s%s %.3g", s.empty() ? "" : ", ", ggml_backend_dev_name(d), r.back()); }
    LOG_WRN("%s: the cards' compute rates, weight bytes x tokens a second: %s\n", __func__, s.c_str());
    return r;
}

// the cache path's one card / split estimate of this start (common_moe_cache_auto_impl), checked once against the first request that times both phases
static moe_cards_in g_cards_in;
static bool         g_cards_set = false, g_cards_one = false;

// The card count cannot change inside a start (the model would load again), so this start's measurement corrects the estimate in the log: the measured prompt
// time stands in for the unknown one card's (on the split: divided by its pipeline factor) and the estimate runs again for this request. Nothing is stored; a pick
// the line overturns becomes a unit case (tests/test-estimate-fork.cpp "moe place"). Called by the server after a request (print_timings).
void common_cards_check(double p_ms, int n_p, double g_ms, int n_g) {
    static bool done = false;
    if (!g_cards_set || done || n_p < 1024 || n_g < 128 || p_ms <= 0) { return; }
    done = true;
    moe_cards_in in = g_cards_in;
    const moe_cards_est e0 = moe_cards_estimate(in, n_p, n_g);
    in.p1 = g_cards_one ? p_ms : p_ms / e0.f;
    const moe_cards_est e = moe_cards_estimate(in, n_p, n_g);
    LOG_WRN("%s: cards: %s at start; measured %.3f ms a prompt token (%d), %.2f ms an answer token (%d): the estimate %s: %s\n", __func__,
        g_cards_one ? "one card" : "the layer split", p_ms, n_p, g_ms, n_g, e.one == g_cards_one ? "holds" : "now picks the other placement", e.why.c_str());
}

// the decode fusions for the placement taken: off unless GGML_CUDA_EW_CHAIN / NORM_Q8 is set
static void place_fusions_pick() {
    const char * fv[2] = { "GGML_CUDA_EW_CHAIN", "GGML_CUDA_NORM_Q8" };
    bool user = false;
    for (const char * v : fv) { user = user || getenv(v) != nullptr; }
    if (!user) {   // off, no trial arm: fusions lost every measured on/off pair (Qwen3.6 split 1483 vs 1602 i/s, Qwen3.8 cache 15.3 vs 15.8 o/s); GGML_CUDA_*=1 turns one on
        decide_fork("fusions", "off", "decode fusions off by default: on lost every measured pair; per-kernel check before any comes back");
    }
}

static void common_moe_cache_auto_impl(common_params & params);

// fork: the default-off features at this start (src/llama-featrows-fork.h, src/llama-featbid-fork.h): which are set by hand, and for each of the others
// what its estimator bid or what the row still waits for. A bid needs this model's and machine's measured token times and an estimator in the row.
// shortcut: no token times are stored per model and machine yet and no row has an estimator, so a start reports and switches nothing; upgrade with the
// parts the decode windows and the prompt passes already count (CPU experts' busy share, uploads, waits) and the first estimators.
// --moe feature-bids=0: no report.
static void common_features_pick(const common_params & params) {
    const char * o = llama_moe_get_opt("feature-bids");
    static bool done = false;   // once a process: a draft's context comes through the auto setup again
    if (done || (o && atoi(o) == 0)) { return; }
    done = true;
    const auto & rows = fb_rows();
    std::map<std::string, bool> by_hand;
    for (const auto & f : rows) {
        const bool env = std::all_of(f.name, f.name + strlen(f.name), [](unsigned char c) { return c == '_' || isdigit(c) || isupper(c); });
        const char * v = env ? getenv(f.name) : llama_moe_get_opt(f.name);
        if (v) { by_hand[f.name] = v[0] != '\0' && strcmp(v, "0") != 0 && strcmp(v, "off") != 0; }
    }
    fb_facts facts;
    facts.v["threads"] = common_cpu_get_num_physical_cores();
    facts.v["cards"]   = (double) g_gpu_used.size();
    facts.v["slots"]   = std::max(1, params.n_parallel);
    const auto picks = fb_solve(rows, by_hand, fb_time(), facts, {}, 0.0, llama_moe_live_get("feature_noise"));
    int n_on = 0, n_hand = 0, n_wait = 0, n_off = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        n_on += picks[i].on && !picks[i].user; n_hand += picks[i].user;
        n_wait += !picks[i].on && !picks[i].user && (rows[i].cls == FB_BIDS || rows[i].cls == FB_NO_PAIR); n_off += !picks[i].on && !picks[i].user && (rows[i].cls == FB_ALGO_OFF || rows[i].cls == FB_BUG_OFF);
        LOG_INF("%s: %s %s: %s%s: %s\n", __func__, rows[i].id, rows[i].name, picks[i].on ? "on" : "off", picks[i].params.empty() ? "" : (" (" + picks[i].params + ")").c_str(), picks[i].why.c_str());
    }
    decide_fork("features", string_format("%d switched on by a bid, %d set by hand", n_on, n_hand),
                string_format("%zu default-off switches: %d wait for a measured pair or an estimator, %d stay off (worse by their method, or a bug)", rows.size(), n_wait, n_off));
}

// --moe sim-vram=MB / sim-ram=MB: every GPU / the RAM reports MB MiB free at start (test runs on a "smaller machine"). Faked now, nothing held
// (the held RAM swapped the two-card machine): ggml-backend.cpp takes the gap off every card's free memory and refuses buffers past it (a real hold before: an early fake let
// allocations go past the card), the RAM readers take sim-ram-held off. Runs before any size is read: the first reading fixes the gap.
static void common_hog(void) {
    static std::vector<ggml_backend_buffer_t> gpu_hog;
    // --moe vram-frac=F (several experiments on one card): this process takes at most F of the smallest card and counts only its own use
    // (GGML_SIM_SHARED, ggml-sim-fork.h); = sim-vram of F x the card's total memory
    static std::string vf_mb;
    if (const char * vf = llama_moe_get_opt("vram-frac"); vf && !llama_moe_get_opt("sim-vram") && atof(vf) > 0.0 && atof(vf) < 1.0) {
        size_t tmin = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!ggml_backend_dev_is_gpu(dev)) { continue; }
            size_t fr = 0, tot = 0;
            ggml_backend_dev_memory(dev, &fr, &tot);
            tmin = tmin == 0 ? tot : std::min(tmin, tot);
        }
        if (tmin > 0) {
            vf_mb = std::to_string((long long) (atof(vf) * (double) tmin / 1048576.0));
            llama_moe_set_opt("sim-vram", vf_mb.c_str());
#if defined(_WIN32)
            _putenv_s("GGML_SIM_VRAM_MB", vf_mb.c_str()); _putenv_s("GGML_SIM_SHARED", "1");
#else
            setenv("GGML_SIM_VRAM_MB", vf_mb.c_str(), 1); setenv("GGML_SIM_SHARED", "1", 1);
#endif
            LOG_WRN("vram-frac: %s of %.2f GiB: this process may use %s MiB of the card, its own use counted\n", vf, tmin / 1073741824.0, vf_mb.c_str());
        }
    }
    const char * hg = llama_moe_get_opt("sim-vram");
    const char * hr = llama_moe_get_opt("sim-ram");
    static bool sim_done = false;
    if (hg && !sim_done) {   // the first reading fixes what each card reports free (ggml-backend.cpp): nothing is held
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!ggml_backend_dev_is_gpu(dev)) { continue; }
            size_t free = 0, tot = 0;
            ggml_backend_dev_memory(dev, &free, &tot);
            LOG_WRN("sim-vram: %s reports %.2f GiB free (faked, nothing held)\n", ggml_backend_dev_name(dev), free / 1073741824.0);
        }
    }
    // --moe hog-<card>=MB (hog-CUDA0=7943): take MB MiB on that one card, a control run that holds what something else would (a DSpark draft took 7943 MiB of the
    // x4 card's expert pool: the same cut without the draft separates the smaller cache from the cost of drafting). The --moe parser stores every key in
    // lower case (hog-cuda0), so the card name is looked up in lower case too: with the name as the backend spells it no key ever matched
    static bool hog_done = false;
    for (size_t i = 0; i < ggml_backend_dev_count() && !hog_done; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        std::string key = std::string("hog-") + ggml_backend_dev_name(dev);
        for (char & c : key) { c = (char) tolower((unsigned char) c); }
        const char * h = ggml_backend_dev_is_gpu(dev) ? llama_moe_get_opt(key.c_str()) : nullptr;
        if (!h || atof(h) <= 0) { continue; }
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), (size_t) (atof(h) * 1048576.0));
        if (!buf) { LOG_WRN("hog: could not take %s MiB on %s\n", h, ggml_backend_dev_name(dev)); continue; }
        gpu_hog.push_back(buf);
        LOG_WRN("hog: %s holds %.0f MiB\n", ggml_backend_dev_name(dev), ggml_backend_buffer_get_size(buf) / 1048576.0);
    }
    hog_done = true;
#if defined(_WIN32)
    static bool cap_done = false;
    if (const char * cc = llama_moe_get_opt("commit-cap"); cc && !cap_done) {   // --moe commit-cap=MiB (tests): the low-commit state, nothing held (llama-hostroom-fork.h)
        cap_done = true;
        const size_t cap = (size_t) strtoull(cc, nullptr, 10) << 20;
        if (host_commit_cap_fork(cap)) { LOG_WRN("commit-cap: this process may commit at most %.2f GiB (job object)\n", cap / 1073741824.0); }
        else                           { LOG_WRN("commit-cap: could not set a job limit of %.2f GiB (error %lu)\n", cap / 1073741824.0, (unsigned long) GetLastError()); }
    }
#endif
    if (hr && !sim_done) {   // every reader of the RAM (total and available) takes the gap off: nothing is held (it swapped the two-card machine
        const size_t keep = (size_t) (atof(hr) * 1048576.0), avail = common_ram_available();
        if (avail > keep) {
            llama_moe_set_opt("sim-ram-held", std::to_string(avail - keep).c_str());
#if !defined(_WIN32)   // shared sim is Linux only (ggml-sim-fork.h)
            setenv("GGML_SIM_RAM_KEEP", std::to_string(keep).c_str(), 1);   // GGML_SIM_SHARED (ggml-sim-fork.h): what was given and this process's RSS then
            setenv("GGML_SIM_RAM_RSS0", std::to_string(ggml_sim_own_rss_fork()).c_str(), 1);
#endif
            LOG_WRN("sim-ram: reports %.2f GiB less RAM, about %.2f GiB available (faked, nothing held)\n", (avail - keep) / 1073741824.0, keep / 1073741824.0);
        }
    }
    sim_done = true;
}

// pinned weights for every model, whether or not the expert cache is on (OLMoE fits the VRAM, the placement code returns early, and its weights were mapped:)
// The pinned host buffer of the largest prompt pass (graph inputs: the attention masks and the model's per-token inputs, GLM-5.3-Flash 598,200 bytes per token
// + 2 per token per cell), measured with a no-alloc probe of that pass before any weight is pinned. Pinning big models to the last GiB left GLM 3.0 (109.4 GiB)
// a 1.5 GiB pass budget: its 12k prompt ran as 5 passes instead of 3, 520 instead of 641 prompt t/s. The pass is the micro-batch ceiling up to
// 8192 (the pass a 24 GB card can lend for the big models) at the context the cells of a long prompt reach (32k at most).
static size_t common_pass_buffer_reserve(common_params & params) {
    auto mp = common_model_params_to_llama(params);
    auto cp = common_context_params_to_llama(params);
    const uint32_t ub = std::min<uint32_t>(params.n_ubatch > 0 ? params.n_ubatch : 512, 8192);
    cp.n_ubatch = ub;
    cp.n_batch  = std::max(cp.n_batch, ub);
    cp.n_ctx    = params.n_ctx > 0 ? std::min<uint32_t>(params.n_ctx, 32768) : 32768;
    std::vector<ggml_backend_dev_t> devs;
    uint32_t ngl = 0, nskip = 0, nctx = 0, nexp = 0;
    try {
        const auto dmd = common_get_device_memory_data(params.model.get_paths(), &mp, &cp, devs, ngl, nskip, nctx, nexp, nullptr, GGML_LOG_LEVEL_ERROR);
        if (!dmd.empty()) { return dmd.back().compute; }   // the last entry is the host
    } catch (const std::exception & e) {
        COM_DBG("pass buffer probe failed (%s)\n", e.what());
    }
    return 0;
}

// Room left under the container's memory limit (cgroup v2 memory.max minus memory.current), SIZE_MAX when there is none. In a VM or a container MemAvailable says what the host has,
// not what this process may use (many models will run in dynamic VM environments).
static size_t common_cgroup_room() {
#if defined(__linux__)
    size_t mx = 0, cur = 0;
    std::ifstream fm("/sys/fs/cgroup/memory.max"), fc("/sys/fs/cgroup/memory.current");
    std::string v;
    if (fm >> v && v != "max" && (fc >> cur)) {
        mx = (size_t) strtoull(v.c_str(), nullptr, 10);
        return mx > cur ? mx - cur : 0;
    }
#endif
    return SIZE_MAX;
}

// a program that makes one picture or clip and ends (--moe media-start=1, set by it): its text model only encodes the prompt
static bool common_media_start_fork() {
    const char * o = llama_moe_get_opt("media-start");
    return o && atoi(o) != 0;
}

static void common_auto_pin(common_params & params) {
    const size_t model_size = common_model_file_size(params.model.path);
    // pinned weights (no mmap, llama-server only: startup takes longer, pays off over many requests):
    // cache uploads and prompt processing read them by direct DMA,
    // measured +46% prompt processing, +3-5% decode on GLM-5.3-Flash; used whenever the model fits
    // in the RAM available now minus the margin below; a model that does not is pinned up to that limit and the rest is mapped
    // fork: a GPU that shares system RAM (measured: its memory not faster than RAM) pays for pinned host memory out of its own share: on Windows the Radeon 780M's 16 GB
    // (of 31.3) held the 14.7 GiB of pinned Inkling 2 Mini experts, the KV (200-320 MiB) and the compute buffers no longer fitted, Vulkan ended in a GPU page fault.
    // The weights go to plain RAM instead (no host buffer, read, not mapped): both backends then ran the 18642-token prompt (the 8 GB laptop)
    if (g_shared_ram_place && (params.auto_pin || params.pin_explicit) && params.load_mode == LLAMA_LOAD_MODE_AUTO) {
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        params.no_host   = true;
        llama_moe_decision_fork("pin", "off", "the GPU shares system RAM: pinned host memory comes out of its share; weights read into plain RAM (no host buffer, not mapped)");
        return;
    }
    if (g_gpu_shared_only && !g_shared_ram_place && (params.auto_pin || params.pin_explicit) && params.load_mode == LLAMA_LOAD_MODE_AUTO) {
        // the expert cache on an iGPU (model past RAM): the same budget below, in plain RAM (no host buffer: its pinned pages come out of the iGPU's share)
        params.no_host = true;
        llama_moe_decision_fork("pin", "plain RAM", "the GPU shares system RAM: no pinned host memory, the budget below holds weights in plain RAM");
    }
    if ((params.auto_pin || params.pin_explicit) && params.load_mode == LLAMA_LOAD_MODE_AUTO) {
        size_t avail = std::min(common_ram_available(true), common_cgroup_room());
        // the room for a part pin (the model does not fit): the commit left WITHOUT the margin added back. A part pin means weights stream, and the buffers that
        // come after the pin (the scheduler's read ring, layer-major's state rows, the CPU side of the graphs, the RAM pool's first piece) need commit beyond the
        // 0.5 GiB reserve. Ergo 8g sim: the add-back made the pin 9.7 instead of 6.2 GiB, 0.14 GiB of commit was left, the ring (512 MiB) and the state
        // rows (493 MiB) were refused and every cell failed; at 6.2 GiB 3.6 GiB stayed free and it ran. A whole pin (Inkling the 8 GB laptop) keeps the add-back.
        const size_t pass_buf = common_media_start_fork() ? 0 : common_pass_buffer_reserve(params);   // the largest prompt pass's host buffer, also taken off the part pin's commit below
        size_t avail_part = avail;
        // the commit a whole pin may take: the part pin's cap (the host work after the pool and the pass buffer kept). the 8 GB laptop (18.6 GiB of commit,
        // 6.9 GiB of free VRAM): Inkling's 10.6 GiB passed the whole-pin test on the commit with the margin added back, the VRAM pool left 1.02 GiB of commit
        // and the third prompt call ended in "bad allocation" (rel_q6a_w10, inkdecw10b; b17509 pinned 6 GiB and ran)
        size_t whole_cap = SIZE_MAX;
        size_t commit_cap = SIZE_MAX;   // what the commit leaves a part pin (SIZE_MAX: no commit limit read); avail_ram: the RAM side alone
#if defined(_WIN32)
        {   // fork: the devices' allocations still to come are committed too (WDDM): the pin leaves them their share of the commit, free VRAM as their ceiling.
            // the 8 GB laptop: 21.8 GiB of commit left, 14.7 GiB pinned, 6.3 GiB left for a 3.3 GiB KV arena, the graphs and CUDA: "bad allocation" at the first decode
            size_t vram = 0;
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (!ggml_backend_dev_is_gpu(dev) || (!params.devices.empty() && std::find(params.devices.begin(), params.devices.end(), dev) == params.devices.end())) { continue; }   // only the cards this run uses commit (-dev)
                size_t fr = 0, tot = 0;
                ggml_backend_dev_memory(dev, &fr, &tot);
                vram += fr;
            }
            size_t phys = 0, commit = 0;
            host_room_fork(&phys, &commit);
            // in MemAvailable terms (host_room_equiv_calc): the margin below is RAM for the OS, taken off the free RAM; the commit left is net of what others
            // committed and keeps only a 0.5 GiB reserve. Taken off both, the 8 GB laptop without a page file (21.6 GiB commit, 6.9 GiB VRAM) could not pin Inkling's
            // 10.6 GiB whole (14.7 < 10.6 + 4 + 0.4) and ran it from a part-filled RAM pool: 250-410 instead of 525-538 prompt i/s
            const auto back = [](size_t x) { return x == SIZE_MAX ? x : x + HOST_COMMIT_MARGIN_BACK; };
            const size_t room = host_room_fork_calc(phys, back(commit), back(host_job_room_fork()), vram);
            // and 1 GiB more of commit for the host work after the card's pool (the CPU threads' read rings, the jit slots, the graphs' host side): the 8 GB laptop Ergo
            // ran out of it (bad_alloc in a ring) when the pin and the VRAM pool took all but 2 GiB; cutting the VRAM pool instead lost the layer-major hold
            const size_t keep_host = (size_t) 1 << 30;
            const size_t part = host_room_fork_calc(phys, commit, host_job_room_fork(), vram);
            // and the largest prompt pass's host buffer, allocated after the pin: the sim with the same rule pinned 10.8 GiB of dense, the VRAM pool took the rest of
            // the commit and the bell's host chains aborted (r1u/r1v Ergo 6.8g/28g/20 GiB)
            avail_part = std::min(avail_part, part > keep_host + pass_buf ? part - keep_host - pass_buf : 0);
            whole_cap  = part > keep_host + pass_buf ? part - keep_host - pass_buf : 0;
            commit_cap = whole_cap;
            if (room < avail) {
                LOG_INF("%s: %.1f GiB of host memory for the pin: %.1f GiB of commit left less %.1f GiB of free VRAM the devices commit too (RAM %.1f GiB free)\n", __func__,
                        room / 1073741824.0, commit / 1073741824.0, vram / 1073741824.0, phys / 1073741824.0);
                avail = room;
            }
        }
#else
        {   // GGML_SIM_COMMIT_MB (tests): the Windows rule above under an emulated commit limit, the free VRAM still to be committed taken off
            if (const size_t left = ggml_sim_commit_left_fork(); left != SIZE_MAX) {
                size_t vram = 0;
                for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                    ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                    if (!ggml_backend_dev_is_gpu(dev) || (!params.devices.empty() && std::find(params.devices.begin(), params.devices.end(), dev) == params.devices.end())) { continue; }   // only the cards this run uses commit (-dev)
                    size_t fr = 0, tot = 0;
                    ggml_backend_dev_memory(dev, &fr, &tot);
                    vram += fr;
                }
                // as Windows reads it (host_room_equiv_calc): the commit left is net of others, so the RAM margin taken below is added back to it, less a
                // 0.5 GiB reserve. Without it the sim was 3.5 GiB stricter than the 8 GB laptop (Ergo's pin 5.0 instead of 8.5 GiB)
                const size_t left_b = left + HOST_COMMIT_MARGIN_BACK;
                const size_t room = left_b > vram ? left_b - vram : 0;
                // and 1 GiB for the host work after the pool plus the 0.5 GiB reserve Windows' commit room keeps (host_room_fork_calc): with 1 GiB alone
                // the sim ran out of commit after the VRAM pool and the bell's host chains aborted (r1u Ergo 6.8g/28g/20 GiB commit)
                const size_t keep_sim = ((size_t) 3 << 30) / 2;
                const size_t room_part = left > vram + keep_sim + pass_buf ? left - vram - keep_sim - pass_buf : 0;   // and the pass buffer, as Windows
                LOG_INF("%s: sim-commit: %.1f GiB for a whole pin, %.1f GiB for a part pin (%.1f GiB of commit left less %.1f GiB of free VRAM)\n", __func__,
                        room / 1073741824.0, room_part / 1073741824.0, left / 1073741824.0, vram / 1073741824.0);
                avail = std::min(avail, room);
                avail_part = std::min(avail_part, room_part);
                whole_cap  = room_part;
                commit_cap = room_part;
            }
        }
#endif
        // RAM kept for the system, the KV cache in RAM and the page cache of the mapped rest: a tenth of the machine, at least 4 GiB (a share, not 12 GiB on any machine; was 0 when
        // the model fitted and 4 GiB when it did not earlier), plus the largest prompt pass's pinned host buffer (a full-size pass comes before how much of the model is pinned)
        const size_t ram_total = common_ram_total();
        // kept free at the pool's start: the system's measured floor (llama_ram_floor_bytes_fork: kernel watermarks, Windows' low-memory signal, a supervisor's kill
        // line via LLAMA_RAM_FLOOR_GB) plus the largest prompt pass's pinned host buffer, the one allocation beside the pool. The fixed 4 GiB is gone;
        // what requests need beside the pool is measured live (rp_need_now) and the grows leave it free.
        const size_t margin = llama_ram_floor_bytes_fork() + pass_buf;   // the system's measured floor, no fixed 4 GiB
        llama_moe_set_opt("pass-buf", std::to_string(pass_buf).c_str());   // the RAM pool's grow keeps it free too (llama-moecache-fork.cpp, rp_grow_floor)
        LOG_INF("%s: the largest prompt pass needs a %.1f GiB pinned host buffer (kept free beside the system's floor %.2f GiB at the start)\n", __func__, pass_buf / 1073741824.0, llama_ram_floor_bytes_fork() / 1073741824.0);
        if (avail && model_size + margin <= avail && model_size > whole_cap) {
            LOG_INF("%s: the model (%.1f GiB) passes the RAM test but not the commit cap (%.1f GiB: the host work after the pool and the pass buffer kept): part pin\n",
                    __func__, model_size / 1073741824.0, whole_cap / 1073741824.0);
        }
        if (avail && model_size + margin <= avail && model_size <= whole_cap) {
            params.load_mode        = LLAMA_LOAD_MODE_NONE;
            params.load_pinned_auto = true;
        } else if (avail) {
            // the model does not fit pinned RAM: pin as much as the machine can spare, in tensor order, and map the rest. Never the whole model through mmap behind the
            // user's back. The budget is the reserved huge-page pool (memory nothing else can use) plus the available RAM minus a safety margin for the system.
            // two reads of free RAM: if it grew in between (Windows has no pool term at all) the difference wrapped to 16 EiB and pinned everything (780M smoke)
            const size_t avail_np = common_ram_available(false);
            size_t pool         = avail_part > avail_np ? avail_part - avail_np : 0;
            const size_t mem    = avail_part - pool;
            // pages that cache files of earlier loads hold in the pool are not free now but are evicted when this load needs them (ggml_cuda_hugefs_evict):
            // count the whole 1 GiB pool, else a warm cache file shrinks the budget, the next load gets another buffer size and key, and the two files evict each
            // other (GLM 12k prompt cell: 43.6 GiB pinned, cold fill, rest through the page cache, 24 instead of 700+ prompt t/s)
            if (getenv("GGML_CUDA_HUGEFS")) {
                if (FILE * f = fopen("/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages", "r")) {
                    unsigned long long n = 0;
                    if (fscanf(f, "%llu", &n) == 1) { pool = std::max(pool, (size_t) n << 30); }
                    fclose(f);
                }
            }
            // The start value from the ratio of RAM to model:
            // what is not pinned and not kept for the system is page cache for the mapped rest, which needs a share h of its bytes cached: avail - pin = margin + h * (model - pin),
            // so pin = (avail - margin - h * model) / (1 - h). The Engram table (TENSOR_READ_LAZY) is never pinned by the loader whatever the budget says and a token touches a few hundred of its
            // bytes, so it is no part of model here (model minus Engram). DeepSeek on 125 GiB, 100 and 500 tokens: 78 GiB pinned 7 and 34 prompt t/s, 96 GiB 11 and 45, 101 GiB 12 and 46.
            // --moe pin-cache=H changes h.
            // --moe rampool, on by default for a model past the budget (the pinned pool is the only RAM tier, heat in, coldest out, no second copy in the page
            // cache that nothing controls): the experts past the budget live in the pool and are read O_DIRECT, so no RAM is kept for their page cache (h = 0) and the pool takes
            // what the margin leaves. rampool=0 keeps the mapped rest and its page cache share (the A/B arm).
            // Not under stock placement: no expert cache, so no pool fills the experts and the loader's no-mapping mode left the CPU layers' experts without bytes
            // (the 8 GB laptop MiMo-V2.6 3bit, 107.7 GiB on 31 GiB RAM: placement stock, "no mmap", the CPU Q2_K dot read no-access memory at warmup, every build).
            const char * rpv = llama_moe_get_opt("rampool");
            const bool rampool = rpv ? atoi(rpv) != 0 : !g_moe_place_stock;
            if (!rpv) { llama_moe_set_opt("rampool", rampool ? "2" : "0"); }
            const double h = rampool ? 0.0 : [] { const char * v = llama_moe_get_opt("pin-cache"); return v ? std::min(0.9, std::max(0.0, atof(v))) : 0.15; }();
            const size_t engram = common_model_tensor_bytes(params.model.path, [](const char * name) { return strstr(name, "engram_kv") != nullptr; });
            const double eq = ((double) mem - (double) margin - h * (double) (model_size - std::min(engram, model_size))) / (1.0 - h);
            params.load_pin_budget = pool + (eq > 0 ? (size_t) eq : 0);
            // The RAM pool above the loader's budget where the commit is the limit: `mem` is min(RAM available, commit cap) and the margin (RAM for the OS) came
            // off it, so off the commit too, which is already net of every other process and of the host work kept above (commit_cap). The pool's start is
            // min(RAM available - margin, commit cap); its chunks check the commit left themselves (rp_alloc). The loader's pin keeps the lower budget (the
            // buffers after it are not checked: Ergo 8g sim). the 8 GB laptop Qwen4 without a page file: 8.3 GiB where 12.3 fit, its experts need 11.7.
            if (rampool && commit_cap != SIZE_MAX && h == 0.0) {
                const size_t ram_side = avail > margin ? avail - margin : 0;   // avail: RAM available (and the whole-pin commit room)
                const size_t pool_eq  = std::min(ram_side, commit_cap);
                const size_t base     = eq > 0 ? (size_t) eq : 0;
                if (pool_eq > base) {
                    llama_moe_set_opt("pin-pool-extra", std::to_string(pool_eq - base).c_str());
                    LOG_INF("%s: the RAM pool may start %.1f GiB above that: min(RAM available %.1f - kept free %.1f, commit cap %.1f GiB)\n", __func__,
                            (pool_eq - base) / 1073741824.0, avail / 1073741824.0, margin / 1073741824.0, commit_cap / 1073741824.0);
                }
            }
            LOG_INF("%s: pin start %.1f GiB = (available %.1f - kept free %.1f - %.2f x (model %.1f - Engram %.1f)) / (1 - %.2f), reserved pool %.1f GiB\n", __func__,
                    params.load_pin_budget / 1073741824.0, mem / 1073741824.0, margin / 1073741824.0, h, model_size / 1073741824.0, engram / 1073741824.0, h, pool / 1073741824.0);
            // --moe pin-pct=N: at most N% of the machine's RAM pinned (the reserved pool always counts). Pinning all it can left DeepSeek (232 GiB) 12 GiB beside 109 GiB pinned: the page cache of the
            // mapped rest stayed at 0, the kernel scanned 140 million pages a second and a second request's 16k pass read at 335 MB/s (fork/runs/paths.csv dsp-*)
            if (const char * pct = llama_moe_get_opt("pin-pct"); pct && ram_total > 0) {
                params.load_pin_budget = std::max(pool, std::min(params.load_pin_budget, ram_total / 100 * (size_t) std::max(0, atoi(pct))));
            }
            llama_moe_set_opt("pin-budget", std::to_string(params.load_pin_budget).c_str());
        }
    }
}

// fork (--moe dense-cache, on unless =0): where the tensors the loader converts (dense-q8, hc-q8) are kept for the next start: the model's directory, named after the
// model file, its size and the conversion settings (llama-densecache-fork.h). Not with a side file of the user's own (--moe tensor-file).
void common_dense_cache_fork(const common_params & params);   // the picture program calls it before it asks for the size of its text model
void common_dense_cache_fork(const common_params & params) {
    const auto off = [](const char * k) { const char * v = llama_moe_get_opt(k); return v && atoi(v) == 0; };
    const char * dt = llama_moe_get_opt("dense-type");
    const bool dense = !off("dense-q8") && !(dt && strcmp(dt, "off") == 0), hc = !off("hc-q8");
    if (off("dense-cache") || llama_moe_get_opt("tensor-file") || params.model.path.empty() || !(dense || hc)) { return; }
    const std::string types = std::string(dense ? (dt ? dt : "q6_k") : "nodense") + (hc ? ".hc-q8" : "");
    const std::filesystem::path mdir = std::filesystem::path(params.model.path).parent_path();   // beside the model: it lives and goes with the model's disk
    const std::string path = llama_dense_cache_name_fork((mdir.empty() ? std::filesystem::path(".") : mdir).string(), params.model.path, common_model_file_size(params.model.path), types);
    llama_moe_set_opt("dense-cache-path", path.c_str());
    llama_moe_set_opt("dense-cache-model", params.model.path.c_str());
}

static void common_moe_cache_auto(common_params & params) {
    common_dense_cache_fork(params);
    common_hog();
    common_moe_cache_auto_impl(params);
    common_auto_pin(params);
    // a budget given by hand (--moe pin-budget, run.py -nm GB, with -lm mmap) takes the same RAM pool default as a computed one (above): the experts past it
    // live in the pool and are read O_DIRECT, not mapped. Was unset on this path: DeepSeek 4.1 + DSpark -nm 90 kept 33.6 GiB of experts mapped (bug-log 19)
    if (!llama_moe_get_opt("rampool") && llama_moe_get_opt("pin-budget") && atoll(llama_moe_get_opt("pin-budget")) > 0) {
        llama_moe_set_opt("rampool", g_moe_place_stock ? "0" : "2");
        LOG_INF("%s: pin budget given: RAM pool %s for the experts past it (--moe rampool=0: mapped)\n", __func__, g_moe_place_stock ? "off (stock placement)" : "on");
    }
    // The VRAM the expert pool leaves free for CUDA's own use after it is the need an earlier session measured on the same card, driver and build (the
    // engine stores it, vram_margin), else 384 MiB; --moe margin_mb=N sets it by hand. The rule that stood here (0.1 MiB per micro-batch token, 8% on
    // small cards) set margin_mb, which no engine setting read earlier: every pool was sized with the 384 MiB default. The build is part of the
    // stored need's key (a new build measures again).
    params.moe_opts += (params.moe_opts.empty() ? "" : ",") + std::string("build-id=") + std::to_string(llama_build_number()) + "-" + llama_commit();
    // The planner's stored posteriors are valid only where the same features give the same time: the RAM pool, the load mode and a simulated VRAM/RAM
    // size change what an upload costs (the pool's SSD wait, the pin ring, the bytes held), so they key the posteriors too (regime=...; the planner
    // reads it next to build-id).
    {
        auto opt = [&](const char * k) -> std::string {
            const std::string o = "," + params.moe_opts + ",", key = std::string(",") + k + "=";
            const size_t i = o.find(key);
            return i == std::string::npos ? "" : o.substr(i + key.size(), o.find(',', i + key.size()) - i - key.size());
        };
        // staging=0 too: a split pass streams into the cache's blocks there (GLM 3.0 12k: the staged split's 11.6 s stood as the prediction of a pass that took 15.5 s)
        const std::string rp = opt("rampool"), sv = opt("sim-vram"), sr = opt("sim-ram");
        // --moe staging=0 is the default now: a prompt streams into the cache's own blocks, no staging slots (--moe staging=1 keeps them). The engine
        // reads the key in several places, so the default is written into the options here, once, with what arg.cpp does for the key. Measured at 200 W a card,
        // staged against staging=0, 12k prompts: Qwen3.8 at 8 GiB a card 1181 / 1507 prompt tokens/s on one card, 1390 / 1729 expert split; GLM 3.0 576 / 571 on
        // one card, 642 / 642 expert split, 16.9 / 16.4 s a dense split pass; DeepSeek 532 / 533.
        std::string st = opt("staging");
        // (set in the engine at once, as arg.cpp sets a key it parses: the model loads before llama_moe_set_options passes this string on, and with the key only in
        // the string the code that ran during the load saw the staged default while the context was built without staging: the start-up probe measured 58.5 GiB for
        // a 16384-token graph where an explicit --moe staging=0 measures 7.0, every prompt ran in passes of at most 3744 tokens, GLM 3.0 60k 214 prompt t/s)
        if (st.empty()) { st = "0"; params.moe_opts += ",staging=0"; params.prefetch_experts_slots = 0; llama_moe_set_opt("staging", "0"); }
        params.moe_opts += std::string(",regime=rp") + (rp.empty() ? "0" : rp) + ".lm-" + llama_load_mode_name(params.load_mode) + (sv.empty() ? "" : ".sv" + sv) + (sr.empty() ? "" : ".sr" + sr) +
                           (st.empty() ? "" : ".st" + st);
    }
    COM_DBG("moe_cache_slots=%d ctx=%d batch=%d ubatch=%d threads=%d threads_batch=%d repack=%s ngl=%d tensor_overrides=%zu fit=%s\n",
        params.n_moe_cache_slots, params.n_ctx, params.n_batch, params.n_ubatch, params.cpuparams.n_threads,
        params.cpuparams_batch.n_threads, params.no_extra_bufts ? "off" : "on", params.n_gpu_layers,
        (size_t) std::count_if(params.tensor_buft_overrides.begin(), params.tensor_buft_overrides.end(), [](const auto & o) { return o.pattern != nullptr; }),
        params.fit_params ? "on" : "off");
}

// KV growth (fork/docs/kv-grow.md): the KV lives in the expert pool behind the compute lend whenever the expert cache is on; --moe kv-tail=0 turns it off
static void common_kv_tail_default(const common_params & params) {
    if (params.moe_opts.find("kv-tail") == std::string::npos) {
        llama_moe_set_opt("kv-tail", "1");
        if (params.moe_opts.find("kv-token-major") == std::string::npos) { llama_moe_set_opt("kv-token-major", "1"); }
    }
}

static int g_dense_movable_fork = 0;   // the layer count of a dense model whose card layers may come and go in the pool, 0: none do
static bool g_dense_stay_fork = false;   // --moe dense-layers=stay: no layer is loaded to pinned RAM to come and go; a model that is not whole on the cards is fitted with fixed layers (dense_stay_refit)
static bool g_dense_layers_given_fork = false;   // --moe dense-layers was given: the default's own choice between stay and entries is off (dense_entries_auto)
static uint32_t g_dense_ubatch_fixed_fork = 0;   // the pass of a model with fixed layers (before the raise the moving layers made room for)
LLAMA_API bool llama_gpu_probe_layer_fork(const ggml_backend_dev_t * devs, int n_dev, int type, int64_t n_embd, double layer_bytes, const int * toks, int n, double * us);   // src/llama-gpu-probe-fork.cpp
LLAMA_API bool llama_gpu_probe_cut_fork(const ggml_backend_dev_t * devs, int n_dev, const double * share, int type, int64_t n_embd, double layer_bytes, const int * toks,
                                        int n, double * us);
static bool g_halves_on_fork = false;   // this start cuts every matrix over the cards by its own pick (common_dense_halves)

// The memory of the cards from dry runs at two context sizes as in common_auto_ctx: what is cut by the cards' parts when every matrix is (the weights, a draft's, the KV), what
// each card has whole (the graphs' buffers), and with whole layers per card (a layer split) what each holds. params: the split mode, the cards and the pass are set.
// false: a dry run failed
static bool common_cut_room(common_params & params, cut_room & r, uint32_t & trained) {
    r = cut_room();
    r.ctx[0] = 8192;
    r.ctx[1] = 32768;
    trained  = 0;
    const bool draft = params.speculative.has_dft();
    const bool mtp   = std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    common_params pd = common_base_params_to_speculative(params);
    const auto cards_end = std::find(params.devices.begin(), params.devices.end(), nullptr);
    try {
        for (int i : { 0, 1 }) {
            r.card[i].assign(cards_end - params.devices.begin(), 0.0);
            if (i == 0) { r.model = r.card[0]; }
            for (int k = 0; k < (draft || mtp ? 2 : 1); ++k) {
                common_params & p = k ? pd : params;
                auto mp = common_model_params_to_llama(p);
                auto cp = common_context_params_to_llama(p);
                cp.n_ctx = r.ctx[i];
                if (k) {
                    cp.n_rs_seq = 0;
                    cp.n_ubatch = std::min<uint32_t>(cp.n_ubatch, 512);   // a draft reads the prompt in passes of its own, 512 tokens at most count (common_speculative_draft_ubatch)
                    if (mtp) { cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP; }
                }
                std::vector<ggml_backend_dev_t> devs;
                uint32_t ngl = 0, nskip = 0, nctx = 0, nexp = 0;
                const auto measure = [&] { return common_get_device_memory_data(p.model.get_paths(), &mp, &cp, devs, ngl, nskip, nctx, nexp, nullptr, GGML_LOG_LEVEL_ERROR); };
                common_device_memory_data_vec dmd;
                try {
                    dmd = measure();
                } catch (const std::runtime_error & e) {   // a draft that reads the target's context (Gemma 4's MTP head) is measured beside a dry one, as in common_fit_params
                    if (!k || !fit_retry_with_dry_target_fork(e.what())) { throw; }
                    auto mt = common_model_params_to_llama(params);
                    auto ct = common_context_params_to_llama(params);
                    mt.no_alloc  = true;
                    mt.load_mode = LLAMA_LOAD_MODE_NONE;
                    ct.n_ctx     = r.ctx[i];
                    llama_model_ptr   m(common_model_load(params.model.get_paths(), mt));
                    llama_context_ptr t(m ? llama_init_from_model(m.get(), ct) : nullptr);
                    if (!t) { throw; }
                    cp.ctx_other = t.get();
                    dmd = measure();
                }
                for (size_t d = 0; d < devs.size() && d < dmd.size(); ++d) {   // weights and KV are cut by the cards' shares, the graphs' buffers are whole on each
                    const double held = (k && !draft ? 0.0 : (double) dmd[d].model) + (double) dmd[d].context;
                    r.shared[i] += held;
                    r.fixed[i]  += (double) dmd[d].compute;
                    const size_t c = std::find(params.devices.begin(), cards_end, devs[d]) - params.devices.begin();
                    if (c < r.card[i].size()) { r.card[i][c] += held + (double) dmd[d].compute; if (!k && i == 0) { r.model[c] = (double) dmd[d].model; } }
                }
                if (!k) { trained = nctx; }
            }
        }
    } catch (const std::exception & e) {
        LOG_WRN("%s: dry run failed (%s): whole layers per card\n", __func__, e.what());
        return false;
    }
    for (size_t d = 0; d < params.devices.size() && params.devices[d]; ++d) {
        size_t f = 0, t = 0;
        ggml_backend_dev_memory(params.devices[d], &f, &t);
        r.room.push_back((double) f - (d < params.fit_params_target.size() ? (double) params.fit_params_target[d] : 0.0));
    }
    return trained > 0;
}

// A model without experts and two or more cards that hold it together: every matrix cut over the cards when the request is faster that way (cut_pick). Each
// card's part comes from its speed and its memory (dsb_matrix_shares: equal cards get equal parts, a slower or a smaller card a smaller one), the cut layer is
// timed with those parts on these cards and their links. true: params are set for it. --moe dense-halves=0: never, 1: whenever it fits; matrix-shares=A/B/..: the
// cards' parts as given (tests). A split mode, layer shares or an adapter given by the user keep the layers.
// pool: the dense pool holds the KV and the graphs. Then only the answer's passes are cut, in the memory of the whole layers, and nothing else of the start changes: the context
// is told (--moe split-by-pass) and the pool's placement, context and passes stay the caller's: false
static cut_gate cut_gate_of(const common_params & params, const std::string & arch, bool plain, bool own_split) {
    const char * o = llama_moe_get_opt("dense-halves");
    cut_gate gate;
    gate.off        = o != nullptr;
    gate.given      = o && atoi(o) != 0;
    gate.plain      = plain;
    gate.embedding  = params.embedding;
    gate.own_split  = params.split_mode != LLAMA_SPLIT_MODE_LAYER || own_split;
    gate.adapters   = !params.lora_adapters.empty() || !params.control_vectors.empty();
    gate.arch       = llama_arch_supports_sm_tensor(llama_arch_from_string(arch));
    gate.shared_gpu = g_gpu_shared_only;
    gate.cards      = g_gpu_used.size();
    gate.max_cards  = GGML_BACKEND_META_MAX_DEVICES;
    return gate;
}

// What common_fit_apply asks once it knows how many of a dense model's layers the cards hold: where a token of the answer meets the weights that wait in RAM. Every way has its own
// estimator (src/llama-estimate-fork.h, estimate_dense_*), here they get what this PC measures now. --moe dense-ram=cpu|sent|cut takes one of them by hand
LLAMA_API double llama_cpu_probe_layer_fork(int type, int64_t n_embd, double layer_bytes, int n_threads);   // src/llama-gpu-probe-fork.cpp
static struct { std::string arch; uint32_t n_embd = 0; bool plain = false; } g_dense_src_fork;   // set where the start reads the model's file
static double g_dense_claim_us_fork = 0.0;   // what the way taken claims for a token of the answer; common_warmup_decode_fork times it. 0: nobody was asked
typedef void (*offload_min_fork_t)(int);
static std::vector<offload_min_fork_t> offload_min_procs() {   // empty: a card's backend has none
    std::vector<offload_min_fork_t> r;
    for (ggml_backend_dev_t d : g_gpu_used) {
        auto f = (offload_min_fork_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(d), "ggml_backend_fork_offload_min_fork");
        if (!f) { return {}; }
        r.push_back(f);
    }
    return r;
}
// n_threads: the count the answer starts with, not the pool's limit (64 threads on 32 cores took 10.4 ms a layer, 32 take 2.8: the CPU's way lost with 415 ms claimed for 117)
static int common_dense_ram_way(const common_params & params, int n_threads, int n_layer, int n_fit, bool own_split) {
    const char * given = llama_moe_get_opt("dense-ram");
    int hand = -1;
    for (int w = 0; w < DENSE_N_WAYS && given; ++w) { if (strcmp(given, dense_way_name(w)) == 0) { hand = w; } }
    if (given && hand < 0) { LOG_WRN("%s: --moe dense-ram=%s is no way (cpu, sent or cut): the planner picks\n", __func__, given); }
    if (hand == DENSE_CPU || n_layer <= 0 || n_fit >= n_layer || g_gpu_used.empty() || g_dense_src_fork.n_embd == 0) { return DENSE_CPU; }
    cut_gate gate = cut_gate_of(params, g_dense_src_fork.arch, g_dense_src_fork.plain, own_split);
    gate.bytes = 1; gate.room = 2;   // the cards need not hold the model here
    const char * no_cut = cut_refused(gate);
    const bool can[DENSE_N_WAYS] = { true, !g_gpu_shared_only && !offload_min_procs().empty(), !no_cut };
    const int64_t   t0   = ggml_time_us();
    const size_t    N    = g_gpu_used.size();
    const ggml_type type = common_model_main_type(params.model.path);
    dense_way_in in;
    in.n_layer = n_layer;
    in.n_fit   = n_fit;
    in.layer_b = (double) common_model_file_size(params.model.path) / n_layer;
    in.kv_layer_b = g_dense_kv_tok_fork / n_layer * (moe_auto_est_prompt(params) + moe_auto_est_gen(params));
    const std::vector<int> toks = { 1, 256, 512, 2048 };   // an answer's token; the others are what the pipeline's curve asks for later (llama_gpu_layer_curve_fork)
    std::vector<double> us(N * toks.size(), 0.0);
    if (llama_gpu_probe_layer_fork(g_gpu_used.data(), (int) N, type, g_dense_src_fork.n_embd, in.layer_b, toks.data(), (int) toks.size(), us.data())) {
        for (size_t j = 0; j < N; ++j) { in.card_us.push_back(us[j * toks.size()]); }
    }
    for (ggml_backend_dev_t d : g_gpu_used) { in.link_bps.push_back(llama_moe_link_gbs_fork(d) * 1e9); }
    if (can[DENSE_CUT]) {
        const std::vector<double> equal(N, 1.0 / N);
        const int one = 1;
        if (!llama_gpu_probe_cut_fork(g_gpu_used.data(), (int) N, equal.data(), type, g_dense_src_fork.n_embd, in.layer_b, &one, 1, &in.cut_us)) { in.cut_us = 0.0; }
    }
    // the probe's layer may lie in the CPU's cache, a model's never does: no faster than the RAM is read
    const auto & topo = common_cpu_topo_get_fork();
    in.cpu_us = llama_cpu_probe_layer_fork(type, g_dense_src_fork.n_embd, in.layer_b, n_threads);
    if (in.cpu_us > 0.0 && topo.plateau_gbs > 0.0) { in.cpu_us = std::max(in.cpu_us, in.layer_b / topo.plateau_gbs / 1e3); }
    const dense_way_bids b = dense_way_pick(in, can);
    const int way = hand >= 0 && can[hand] ? hand : b.pick;
    g_dense_claim_us_fork = std::isinf(b.us[way]) ? 0.0 : b.us[way];
    std::string bids, each;
    for (int w = 0; w < DENSE_N_WAYS; ++w) { bids += string_format("%s%s ", w ? ", " : "", dense_way_name(w)) + (std::isinf(b.us[w]) ? std::string("no claim") : string_format("%.1f ms", b.us[w] / 1e3)); }
    for (size_t j = 0; j < N; ++j) { each += string_format("%s%.0f us and %.1f GB/s", j ? ", " : "", j < in.card_us.size() ? in.card_us[j] : 0.0, in.link_bps[j] / 1e9); }
    decide_fork("dense_ram", dense_way_name(way), string_format("a token of the answer: %s%s; measured here: a layer of %.0f MiB on each card and its link %s, cut over the cards %.0f us%s%s, on the CPU %.0f us with %d threads; "
                "%d of %d layers on the cards, %.0f with all the KV there (%.2f s; --moe dense-ram=cpu|sent|cut)", bids.c_str(), way == b.pick ? "" : " (set by hand)", in.layer_b / 1048576.0, each.c_str(),
                in.cut_us, no_cut ? ": " : "", no_cut ? no_cut : "", in.cpu_us, n_threads, n_fit, n_layer, dense_fit_with_kv(in), (ggml_time_us() - t0) / 1e6));
    return way;
}

// a model that hears or speaks and does not see: its second file says so. No such file: not one
static bool common_sound_only(const std::string & mmproj) {
    if (mmproj.empty()) { return false; }
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(mmproj.c_str(), gp);
    if (!g) { return false; }
    bool sound = false, sight = false;
    for (int64_t i = 0; i < gguf_get_n_kv(g); ++i) {
        const std::string k = gguf_get_key(g, i);
        if (k.compare(0, 9, "clip.has_") != 0 || gguf_get_kv_type(g, i) != GGUF_TYPE_BOOL || !gguf_get_val_bool(g, i)) { continue; }
        (k.find("audio") != std::string::npos ? sound : sight) = true;
    }
    gguf_free(g);
    return sound && !sight;
}
// such a model goes whole on one card (one_pass_card); cards or a split given by hand stay. --moe sound-one-card=0: its layers over all cards, as before
static bool common_sound_card(common_params & params) {
    const char * o = llama_moe_get_opt("sound-one-card");
    const bool own = !params.devices.empty() || params.split_mode != LLAMA_SPLIT_MODE_LAYER ||
                     std::any_of(std::begin(params.tensor_split), std::end(params.tensor_split), [](float v) { return v != 0.0f; });
    if ((o && atoi(o) == 0) || params.fork_off || own || g_gpu_used.size() < 2 || !common_sound_only(params.mmproj.path)) { return false; }
    std::vector<double> free_b, rate;
    for (ggml_backend_dev_t d : g_gpu_used) {
        size_t f = 0, t = 0; ggml_backend_dev_memory(d, &f, &t);
        free_b.push_back((double) f); rate.push_back(llama_gpu_rate_fork(d));
    }
    // shortcut: the weights of both files count, the KV does not: it grows in the pool with the requests, and a recording's is a few MiB
    const int k = one_pass_card((double) common_model_file_size(params.model.path) + (double) common_model_file_size(params.mmproj.path), free_b, rate);
    if (k < 0) { return false; }
    params.devices = { g_gpu_used[k], nullptr };
    decide_fork("sound_card", ggml_backend_dev_name(g_gpu_used[k]), "a request of a model that only hears or speaks is one pass: several cards have nothing to do at the same time (--moe sound-one-card=0: all cards)");
    return true;
}

static cut_in g_cut_in_fork;       // what the cards took for a layer, and the time of the cut when it was picked: common_dense_one_card reads both
static double g_cut_ms_fork = 0.0;
static bool common_dense_halves(common_params & params, const std::string & arch, int n_layer, uint32_t n_embd, bool plain, bool prefer_in, bool prefer_out, bool pool) {
    const char * o = llama_moe_get_opt("dense-halves");
    const bool given = o && atoi(o) != 0;
    // The prompt on whole layers, the answer on every matrix's parts (llama-matrix-split-fork.h). --moe split-by-pass=0: prompt and answer on the parts, the way before it.
    // shortcut: equal parts, priced as such by the probe; parts by the cards' speeds once the cut takes them. Parts given by hand take the way before it
    const char *      bp  = llama_moe_get_opt("split-by-pass"), * forced = llama_moe_get_opt("matrix-shares");
    const std::string how = bp ? bp : forced ? "0" : "1";
    const bool        by_pass = atoi(how.c_str()) != 0;
    llama_moe_set_opt("split-by-pass", "0");   // the context reads it: off until this start picks it
    g_halves_on_fork = false;
    g_cut_in_fork = cut_in();
    g_cut_ms_fork = 0.0;
    if (params.fork_off || n_layer <= 0 || n_embd == 0) { return false; }
    const size_t bytes = common_model_file_size(params.model.path);
    size_t room = 0;
    for (ggml_backend_dev_t d : g_gpu_used) { size_t f = 0, t = 0; ggml_backend_dev_memory(d, &f, &t); room += f; }
    cut_gate gate = cut_gate_of(params, arch, plain, std::any_of(std::begin(params.tensor_split), std::end(params.tensor_split), [](float v) { return v != 0.0f; }));
    gate.bytes      = (double) bytes;
    gate.room       = (double) room;
    if (const char * no = cut_refused(gate)) {
        decide_fork("dense_halves", "off", std::string(no) + ": whole layers per card");
        return false;
    }
    const size_t N = g_gpu_used.size();
    cut_in in;
    in.n_layer = n_layer;
    in.toks    = { 1, 256, 512, 1024, 2048 };
    const size_t n = in.toks.size();
    in.card.assign(N, std::vector<double>(n, 0.0));
    in.cut.assign(n, 0.0);
    const int64_t   t0   = ggml_time_us();
    const ggml_type type = common_model_main_type(params.model.path);
    const double    n_p  = prefer_out && !prefer_in ? 0.0 : moe_auto_est_prompt(params), n_g = prefer_in && !prefer_out ? 0.0 : moe_auto_est_gen(params);
    {
        std::vector<double> us(N * n, 0.0);
        if (!llama_gpu_probe_layer_fork(g_gpu_used.data(), (int) N, type, n_embd, (double) bytes / n_layer, in.toks.data(), (int) n, us.data())) {
            decide_fork("dense_halves", "off", "a card could not run the probe layer: whole layers per card");
            return false;
        }
        for (size_t j = 0; j < N; ++j) { in.card[j].assign(us.begin() + j * n, us.begin() + (j + 1) * n); }
        g_cut_in_fork = in;
    }
    const auto list = [](const std::vector<double> & v, const char * f) { std::string s; for (double x : v) { s += (s.empty() ? "" : "/") + string_format(f, x); } return s; };
    std::vector<double> alone(N), share, cap;
    for (size_t j = 0; j < N; ++j) { alone[j] = cut_card_us(in, j, n_p, n_g) / 1e3; }
    if (forced) {
        double sum = 0.0;
        for (const char * q = forced; share.size() < N; ) { char * end = nullptr; const double v = strtod(q, &end); if (end == q) { break; } share.push_back(std::max(0.0, v)); sum += share.back(); q = *end == '/' || *end == ':' ? end + 1 : end; }
        share.resize(N, 0.0);
        if (!(sum > 0.0)) { forced = nullptr; } else { for (double & v : share) { v /= sum; } }
    }
    const double min_share = (double) ggml_blck_size(type) / n_embd;   // a part smaller than a block of the weights is none
    if (by_pass) { share.assign(N, 1.0 / N); } else if (!forced) { share = dsb_matrix_shares(alone, {}, min_share); }
    const common_params before = params;
    const auto off = [&](const std::string & why) { params = before; decide_fork("dense_halves", "off", why); return false; };
    halves_est e;
    std::string why;
    uint32_t ctx = 0, trained = 0, most = 0;
    cut_room rm;
    const bool grow = !params.fork_off && (!llama_moe_get_opt("ctx-grow") || atoi(llama_moe_get_opt("ctx-grow")) != 0);   // the server's rule (ctx_grow_steps)
    std::vector<ggml_backend_dev_t> devs;
    std::vector<double> sh;
    for (int round = 0; round < 3; ++round) {
        devs.clear(); sh.clear();
        for (size_t j = 0; j < N && j < share.size(); ++j) { if (share[j] > 0.0) { devs.push_back(g_gpu_used[j]); sh.push_back(share[j]); } }
        if (devs.size() < 2) { return off("one card takes every matrix (parts " + list(share, "%.2f") + "): whole layers per card"); }
        if (!llama_gpu_probe_cut_fork(devs.data(), (int) devs.size(), sh.data(), type, n_embd, (double) bytes / n_layer, in.toks.data(), (int) n, in.cut.data())) {
            return off("a card could not run the cut probe layer: whole layers per card");
        }
        e = cut_pick(in, n_p, n_g, by_pass ? 0.0 : -1.0);   // the KV's moves are added once the dry run knows its size
        std::string probe;
        for (size_t i = 0; i < n; ++i) {
            probe += string_format("%s%d:", i ? "; " : "", in.toks[i]);
            for (size_t j = 0; j < N; ++j) { probe += string_format(" %.0f,", in.card[j][i]); }
            probe += string_format(" %.0f", in.cut[i]);
        }
        why = string_format("a request of %.0f prompt and %.0f answer tokens: whole layers per card %.2f s, %s %.2f s (one %s layer of %.0f MiB, us at tokens: each card, "
                "cut: %s; probe %.2f s); parts %s %s (a card alone, ms a layer of the request: %s%s%s); --moe dense-halves=0|1 sets it, matrix-shares=A/B the parts",
                n_p, n_g, e.layers_ms / 1e3, by_pass ? "the answer's matrices cut" : "every matrix cut", e.halves_ms / 1e3, ggml_type_name(type), (double) bytes / n_layer / 1048576.0, probe.c_str(), (ggml_time_us() - t0) / 1e6,
                list(share, "%.3f").c_str(), by_pass ? "equal" : forced ? "as given" : "by the cards' speeds within their memory", list(alone, "%.1f").c_str(),
                cap.empty() ? "" : "; shares their memory holds: ", list(cap, "%.2f").c_str());
        if (!e.halve && !given) { return off(why); }
        params = before;
        params.devices.assign(devs.begin(), devs.end());
        params.devices.push_back(nullptr);
        if (!by_pass) {
            params.split_mode = LLAMA_SPLIT_MODE_TENSOR;
            if (*std::max_element(sh.begin(), sh.end()) - *std::min_element(sh.begin(), sh.end()) > 1e-9) {   // equal parts stay the loader's own halves
                for (size_t j = 0; j < sh.size(); ++j) { params.tensor_split[j] = (float) sh[j]; }
            }
            if (!params.ubatch_user && e.pass > 0) { params.n_ubatch = e.pass; }
            if (const char * p = llama_moe_get_opt("halves-pass")) { params.n_ubatch = std::max(32, atoi(p)); }   // tests
        }
        params.n_batch = std::max(params.n_batch, params.n_ubatch);
        // the pass planner cuts a prompt call into its passes (llama_context::decode): the server hands it the whole prompt, not calls of one pass each.
        // shortcut: a prompt over 64k tokens takes two calls, as in the pool's modes. --moe pass-planner=0: calls of one pass, as before
        if (const char * p = llama_moe_get_opt("pass-planner"); !p || atoi(p) != 0) {
            params.n_batch = std::max<uint32_t>(params.n_batch, 65536u);
            if (!(by_pass && pool)) { llama_moe_set_opt("ctx-grow-batch", "1"); }   // the context starts small and grows before a request: a call is not held to the start context
        }
        if (!common_cut_room(params, rm, trained)) { return off("a dry run failed: whole layers per card; " + why); }
        uint32_t c = 0;   // the longest context the cut takes
        double weights = 0.0, per_token = 0.0;
        if (by_pass) {
            // Whole layers per card and the answer's parts in their memory: the twins on the cards change places (src/llama-halves-fork.h). Beside the layers lie only the other cards'
            // rows of the output matrix and a place for one group of columns, at most a layer's part
            const auto bytes_of = [&](bool (*match)(const char *)) { return (double) common_model_tensor_bytes(params.model.path, match); };
            double out = bytes_of([](const char * name) { return strcmp(name, "output.weight") == 0; });
            if (out == 0.0) { out = bytes_of([](const char * name) { return strcmp(name, "token_embd.weight") == 0; }); }   // tied
            per_token = (rm.shared[1] - rm.shared[0]) / (double) (rm.ctx[1] - rm.ctx[0]);
            weights   = rm.shared[0] - per_token * rm.ctx[0];
            c         = cut_room_ctx_layers(rm, (out + (double) bytes / n_layer) / N, trained);
            most      = cut_room_ctx_layers(rm, 0.0, trained);
            in.placed = rm.model;   // the layers of each card, by their bytes: the output matrix lies on the last one and is none
            in.placed.back() = std::max(0.0, in.placed.back() - out);
            const double layers_b = std::accumulate(in.placed.begin(), in.placed.end(), 0.0);
            for (double & v : in.placed) { v *= n_layer / std::max(1.0, layers_b); }
            LOG_INF("%s: whole layers per card, the twins cut for the answer: %.1f GiB of weights, layers %s, %.1f and %.1f KiB of KV and graphs a token on the first two cards: %u tokens fit, "
                    "%u without the cut (the model's maximum %u)\n", __func__, weights / 1073741824.0, list(in.placed, "%.1f").c_str(),
                    (rm.card[1][0] - rm.card[0][0]) / (rm.ctx[1] - rm.ctx[0]) / 1024.0, (rm.card[1][1] - rm.card[0][1]) / (rm.ctx[1] - rm.ctx[0]) / 1024.0, c, most, trained);
        } else {
            c = cut_room_ctx(rm, trained);
            LOG_INF("%s: cut over %zu cards: %.1f GiB cut by the parts and %.1f GiB on each card at %u tokens of context, %.1f GiB free in all: %u tokens fit (the model's maximum %u)\n",
                    __func__, devs.size(), rm.shared[0] / 1073741824.0, rm.fixed[0] / 1073741824.0, rm.ctx[0], std::accumulate(rm.room.begin(), rm.room.end(), 0.0) / 1073741824.0, c, trained);
        }
        if (c == 0 || (c < (uint32_t) std::max(0, before.n_ctx) && !(by_pass && pool))) {   // the pool's KV takes a smaller format before a request is refused
            return off(string_format("%u tokens of context fit with the matrices cut, %d wanted: whole layers per card", c, before.n_ctx) + "; " + why);
        }
        // the KV is not in the pool here: the context starts at the expected request and a longer one makes it grow (the server's ctx_grow_for), so no card holds KV
        // for a length nobody asked for and the parts are checked against the memory the request in hand needs (cut_start_ctx)
        const uint32_t start = cut_start_ctx(moe_auto_est_prompt(params) + moe_auto_est_gen(params), (uint32_t) std::max(0, params.fit_params_min_ctx), c, grow);
        ctx = before.n_ctx > 0 ? (uint32_t) before.n_ctx : params.ctx_cap > 0 ? std::min(start, params.ctx_cap) : start;
        if (by_pass) {
            const double moved = per_token * (n_p + n_g) + weights, ms = cut_move_ms(moved, N, llama_moe_link_gbs_fork(devs[0]));   // the KV and the weights go to the parts and back once a request
            e = cut_pick(in, n_p, n_g, ms);
            why = string_format("with the layers as placed (%s) and %.1f GiB that go to their parts and back (%.2f s for all of it) the cut takes %.2f s; ", list(in.placed, "%.1f").c_str(), moved / 1073741824.0, ms / 1e3, e.halves_ms / 1e3) + why;
            if (!e.halve && !given) { return off(why); }
            break;
        }
        // what each card's memory holds at this context, for the cards in the cut
        const std::vector<double> held = cut_room_caps(rm, ctx);
        cap.assign(N, 0.0);
        for (size_t j = 0, k = 0; j < N; ++j) { if (share[j] > 0.0) { cap[j] = k < held.size() ? held[k] : 0.0; ++k; } }
        if (forced) {   // given parts are not moved: a card that does not hold its own keeps the layers (it ran out of memory in the load earlier)
            if (const int j = cut_parts_over(share, cap); j >= 0) {
                return off(string_format("card %d holds %.2f of the model at %u tokens of context, its given part is %.2f: whole layers per card", j, cap[j], ctx, share[j]) + "; " + why);
            }
            break;
        }
        // a part that does not fit moves to the others, and the cut is timed again
        std::vector<double> t(N, 0.0);
        for (size_t j = 0; j < N; ++j) { if (share[j] > 0.0) { t[j] = alone[j]; } }
        const std::vector<double> next = dsb_matrix_shares(t, cap, min_share);
        if (next.size() != N) { return off("the cards' memory does not hold the model's parts (shares it holds: " + list(cap, "%.2f") + "): whole layers per card; " + why); }
        double moved = 0.0;
        for (size_t j = 0; j < N; ++j) { moved = std::max(moved, std::fabs(next[j] - share[j])); }
        if (moved < 1e-6) { break; }
        if (round == 2) { return off("the cards' parts did not settle within their memory (parts " + list(next, "%.3f") + "): whole layers per card; " + why); }
        share = next;
    }
    if (by_pass) { llama_moe_set_opt("split-by-pass", how.c_str()); }
    g_cut_ms_fork = e.halves_ms;
    if (by_pass && pool) {
        params = before;
        decide_fork("dense_halves", string_format("on: %zu cards compute every token of the answer, parts %s in the memory of the whole layers; the prompt on whole layers, card after card", devs.size(),
                list(sh, "%.3f").c_str()), why);
        return false;
    }
    params.n_ctx      = (int32_t) ctx;
    // where the growth stops: the context the cards hold with these parts (the server's cap, as -ccap); a context given by hand does not grow. Whole layers per card take a longer one:
    // from there on the answer runs on whole layers too
    most = std::max(ctx, by_pass ? most : cut_room_ctx_parts(rm, sh, trained));
    if (grow && before.n_ctx <= 0) { params.ctx_cap = params.ctx_cap > 0 ? std::min(params.ctx_cap, most) : most; }
    params.fit_params = false;   // nothing left to fit: the cards hold it all, each its part
    g_halves_on_fork  = true;
    decide_fork("dense_halves", string_format("on: %zu cards compute every token, parts %s%s, context %d%s, passes of %d", devs.size(), list(sh, "%.3f").c_str(), forced ? " (given by matrix-shares, not picked)" : by_pass ? " for the answer, the prompt on whole layers" : "", params.n_ctx,
            grow && before.n_ctx <= 0 ? string_format(" growing with the requests up to %u", params.ctx_cap).c_str() : " fixed", params.n_ubatch), why);
    return true;
}
// One card for the whole model unless several are 3 % faster, from the times the cards took for one of its layers; asked behind common_dense_halves, which finds what the
// cut is worth. Only a card that holds the weights with the KV of the longest context is asked, so no context gets shorter by it. kv_b: bytes of KV a cell, all layers whole (a window
// layer counted whole keeps several cards where one might do). Cards, a split or parts given by hand stay. --moe one-card=0: all cards, as before
static bool common_dense_one_card(common_params & params, const common_params & before, int n_layer, uint32_t n_embd, double kv_b, uint32_t trained, bool prefer_in, bool prefer_out) {
    const char * o = llama_moe_get_opt("one-card"), * dh = llama_moe_get_opt("dense-halves");
    const bool own = !before.devices.empty() || before.split_mode != LLAMA_SPLIT_MODE_LAYER || llama_moe_get_opt("matrix-shares") || (dh && atoi(dh) != 0) ||
                     std::any_of(std::begin(before.tensor_split), std::end(before.tensor_split), [](float v) { return v != 0.0f; });
    if ((o && atoi(o) == 0) || before.fork_off || own || g_gpu_used.size() < 2 || n_layer <= 0 || n_embd == 0) { return false; }
    const size_t N = g_gpu_used.size();
    const double bytes = (double) common_model_file_size(before.model.path);
    std::vector<double> free_b;
    for (ggml_backend_dev_t d : g_gpu_used) { size_t f = 0, t = 0; ggml_backend_dev_memory(d, &f, &t); free_b.push_back((double) f); }
    uint32_t cells = before.n_ctx > 0 ? (uint32_t) before.n_ctx : trained;
    if (before.n_ctx <= 0 && before.ctx_cap > 0) { cells = std::min(cells, before.ctx_cap); }
    double hold = bytes + kv_b * cells;
    for (const std::string & f : { before.mmproj.path, before.speculative.draft.mparams.path }) { if (!f.empty()) { hold += (double) common_model_file_size(f); } }
    if (cells == 0 || std::none_of(free_b.begin(), free_b.end(), [&](double f) { return hold < f; })) { return false; }
    cut_in in = g_cut_in_fork;
    if (in.card.size() != N) {   // the cut was refused before anything was timed
        in = cut_in();
        in.n_layer = n_layer;
        in.toks    = { 1, 256, 512, 1024, 2048 };
        std::vector<double> us(N * in.toks.size(), 0.0);
        if (!llama_gpu_probe_layer_fork(g_gpu_used.data(), (int) N, common_model_main_type(before.model.path), n_embd, bytes / n_layer, in.toks.data(), (int) in.toks.size(), us.data())) { return false; }
        for (size_t j = 0; j < N; ++j) { in.card.emplace_back(us.begin() + j * in.toks.size(), us.begin() + (j + 1) * in.toks.size()); }
    }
    const double n_p = prefer_out && !prefer_in ? 0.0 : moe_auto_est_prompt(before), n_g = prefer_in && !prefer_out ? 0.0 : moe_auto_est_gen(before);
    const one_card r = one_card_pick(in, n_p, n_g, g_cut_ms_fork, hold, free_b);
    const std::string why = string_format("a request of %.0f prompt and %.0f answer tokens: %.2f s on the best card alone, %.2f s on %zu cards; several cards must be 3 %% faster (--moe one-card=0: all cards)",
            n_p, n_g, r.one_ms / 1e3, r.several_ms / 1e3, N);
    if (r.card < 0) { decide_fork("one_card", "several cards", why); return false; }
    params = before;   // nothing of a cut that was picked stays
    params.devices = { g_gpu_used[r.card], nullptr };
    llama_moe_set_opt("split-by-pass", "0");
    llama_moe_set_opt("ctx-grow-batch", "0");
    g_halves_on_fork = false;
    decide_fork("one_card", ggml_backend_dev_name(g_gpu_used[r.card]), why);
    return true;
}
static void common_moe_cache_auto_impl(common_params & params) {
    if (params.n_moe_cache_slots != -2) {
        COM_DBG("expert cache set by user (%d), no auto setup\n", params.n_moe_cache_slots);
        if (params.n_moe_cache_slots != 0) { common_kv_tail_default(params); }   // a cache set by hand (llama-perplexity in run.py: --moe-expert-cache -1) keeps its KV in the pool too (task 5)
        return;
    }
    params.n_moe_cache_slots = 0;
    if (params.ctx_cap > 0) { llama_moe_set_opt("place-cells", std::to_string(params.ctx_cap).c_str()); }   // -ccap: no request is longer (llama-model.cpp places the layers)

    const bool user_placement = params.n_gpu_layers != -1 ||
        (!params.tensor_buft_overrides.empty() && params.tensor_buft_overrides[0].pattern != nullptr);
    if (user_placement) {
        COM_DBG("%s\n", "user tensor placement (-ngl/-ot/--cpu-moe), expert cache stays off unless --moe-expert-cache is set");
        return;
    }

    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * gguf = gguf_init_from_file(params.model.path.c_str(), gp);
    if (!gguf) {
        return;
    }
    auto get_uint = [&](const std::string & key) -> uint32_t {
        const int64_t id = gguf_find_key(gguf, key.c_str());
        if (id < 0) {
            return 0;
        }
        switch (gguf_get_kv_type(gguf, id)) {
            case GGUF_TYPE_UINT16: return gguf_get_val_u16(gguf, id);
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(gguf, id);
            default:               return 0;
        }
    };
    const int64_t arch_id = gguf_find_key(gguf, "general.architecture");
    const std::string arch = arch_id < 0 ? "" : gguf_get_val_str(gguf, arch_id);
    const uint32_t n_expert = get_uint(arch + ".expert_count");
    const uint32_t n_expert_used = get_uint(arch + ".expert_used_count");
    // the cache path's one card / split estimate (moe_cards_estimate): the layer count, a looped model's rerun layers (inkling2_loop: 6..17 three times), the hidden state
    const int      n_phys = (int) get_uint(arch + ".block_count"), loop_s = (int) get_uint(arch + ".loop.start"), loop_e = (int) get_uint(arch + ".loop.end"),
                   loop_n = (int) get_uint(arch + ".loop.count");
    const uint32_t n_embd = get_uint(arch + ".embedding_length");
    // the KV of a cell at two bytes a value, every layer keeping all cells (one card or several); a head count that is a row of values counts as all heads
    const uint32_t n_ctx_train = get_uint(arch + ".context_length"), n_head = std::max(1u, get_uint(arch + ".attention.head_count")), n_kv = get_uint(arch + ".attention.head_count_kv"),
                   k_len = get_uint(arch + ".attention.key_length"), v_len = get_uint(arch + ".attention.value_length");
    const double   kv_b = 2.0 * n_phys * (n_kv ? n_kv : n_head) * ((k_len ? k_len : n_embd / n_head) + (v_len ? v_len : n_embd / n_head));
    const bool     folded = gguf_find_key(gguf, "prism.hadamard.version") >= 0;   // folded weights: no half of them (llama-model.cpp refuses -sm tensor)
    gguf_free(gguf);
    // --moe split-by-pass=1 with an expert model: its answers run on every matrix's parts too, the experts cut like any other matrix, when the cards hold it all.
    // When they do not, the expert cache stays: only the matrices beside the experts are cut, and the cache's host steps run between the pieces.
    // shortcut: only on the switch; the planner's times pick it next
    if (const char * by_pass = llama_moe_get_opt("split-by-pass"); n_expert > 0 && by_pass && atoi(by_pass) != 0 && !params.fork_off) {
        const std::string how = by_pass;
        if (common_dense_halves(params, arch, n_phys, n_embd, loop_n <= 1 && !folded, false, false, false)) {
            if (!llama_moe_get_opt("pool-first")) { llama_moe_set_opt("pool-first", "1"); }
            return;
        }
        llama_moe_set_opt("split-by-pass", how.c_str());   // the refusal cleared it; a model or a card that has no parts says so when the first answer asks (matrix_split_fork)
    }
    if (n_expert == 0) {
        size_t vf = 0, vm = 0;
        int    ng = 0;
        common_gpu_free(vf, vm, ng, params.devices);
        if (common_sound_card(params)) { common_gpu_free(vf, vm, ng, params.devices); }
        const std::string pf = std::string(",") + (llama_moe_get_opt("prefer") ? llama_moe_get_opt("prefer") : "") + ",";
        const bool pf_in = pf.find("input") != std::string::npos, pf_out = pf.find("output") != std::string::npos;
        g_dense_src_fork.arch = arch; g_dense_src_fork.n_embd = n_embd; g_dense_src_fork.plain = loop_n <= 1 && !folded;
        const bool pool = dense_pool_on(params.fork_off, ng, llama_moe_get_opt("dense-pool"), params.n_parallel <= 1 || params.kv_unified, params.embedding);
        // the joint device of -sm tensor keeps its own buffers: no pool under it (given by hand, or picked here)
        const common_params before = params;
        bool cut = params.split_mode == LLAMA_SPLIT_MODE_TENSOR || common_dense_halves(params, arch, n_phys, n_embd, loop_n <= 1 && !folded, pf_in, pf_out, pool);
        if (common_dense_one_card(params, before, std::max(n_phys, 0), n_embd, kv_b, n_ctx_train, pf_in, pf_out)) {
            common_gpu_free(vf, vm, ng, params.devices);
            cut = false;
        }
        // under matrix split the cards' pools are made before the joint device, which then takes its weights, KV, graphs and merge buffers from them (llama_pool_open_fork)
        if (cut && !params.fork_off && !llama_moe_get_opt("pool-first")) { llama_moe_set_opt("pool-first", "1"); }
        if (cut || !pool) {
            COM_DBG("%s\n", "not a MoE model, no expert cache");
            return;
        }
        // the pool with no experts in it (llama-moecache-fork.cpp, dense_pool_start): the KV grows in it, the passes are as large as it can lend
        params.n_moe_cache_slots = -1;
        common_kv_tail_default(params);
        llama_moe_set_opt("kv-ctx-given", params.n_ctx != 0 ? "1" : "0");
        if (params.n_ctx == 0) {
            const uint32_t c = common_auto_ctx(params);
            llama_moe_set_opt("kv-budget-ctx", std::to_string(c).c_str());
            params.n_ctx = c ? c : 17408;
        }
        if (!params.ubatch_user) { params.n_ubatch = dense_pool_ubatch(params.n_ctx, pf_in, pf_out); }
        // --moe dense-layers. "stay" (default): the layers the fit leaves in RAM stay there, as in stock: the layers that came and went in the pool were a
        // mechanism of their own beside the cache and come back as cache entries. A model that is whole on the cards keeps the fit it had with "auto" (none of its layers
        // moved), one that is not is fitted with fixed layers at the layer fit's own pass of 512 tokens (common_fit_apply, dense_stay_refit, dense_stay_ubatch). "auto" or a
        // number: the old way. "0": none of it, the fit at the full pass with the draft counted
        g_dense_layers_given_fork = llama_moe_get_opt("dense-layers") != nullptr;
        if (!llama_moe_get_opt("dense-layers")) { llama_moe_set_opt("dense-layers", "stay"); }
        g_dense_stay_fork = strcmp(llama_moe_get_opt("dense-layers"), "stay") == 0;
        g_dense_ubatch_fixed_fork = dense_stay_ubatch(params.n_ubatch, pf_in, pf_out);
        if (strcmp(llama_moe_get_opt("dense-layers"), "0") != 0) {
            g_dense_movable_fork = n_phys;
            if (!params.ubatch_user) { params.n_ubatch = std::max<uint32_t>(params.n_ubatch, 4096); }   // the layers make room for it, no placement pays for it
        }
        params.n_batch = std::max<uint32_t>(params.n_batch, 65536u);
        // the RAM pool owns every weight that stays in RAM, as it owns the experts: the loader leaves this file's to it (not a draft's file)
        if (const char * o = llama_moe_get_opt("dense-rampool"); !(o && atoi(o) == 0)) { llama_moe_set_opt("dense-ram-file", params.model.path.c_str()); }
        decide_fork("placement", "pool without experts", "a dense model: the KV and the graphs live in the pool, the context grows per request");
        return;
    }

    const size_t model_size = common_model_file_size(params.model.path);
    size_t vram_free, vram_max;
    int    n_gpu;
    common_gpu_free(vram_free, vram_max, n_gpu, params.devices);
    llama_moe_decision_fork("stage", "model file size and free VRAM read", "");
    llama_moe_early_bench_fork(params.model.path.c_str());   // SSD maximum, RAM read and PCIe upload rates: measured once, kept in the state file section [machine]
    // ponytail: weights vs free VRAM minus 1 GiB per GPU for context/compute; fit handles the borderline rest
    const size_t reserve = (size_t) n_gpu << 30;
    const char * forced_mode = llama_moe_get_opt("mode");
    const std::string f = forced_mode ? forced_mode : "";
    // the cache holds layers with gate, up and down expert tensors (llama_moe_cache_init_fork), a merged ffn_gate_up_exps too (Inkling 2: split in place at the
    // cache's start). With none the cache placement left every expert in RAM with no cache in front: Inkling 2 Mini on one card before the split, --moe on,
    // decode 31.8 t/s against 78.8 without it
    const bool cacheable = common_model_tensor_bytes(params.model.path, moe_cache_holds_tensor) > 0;
    const bool forced_cache = moe_mode_cache_forced(forced_mode, cacheable ? 1 : 0);
    if (f == "cache" && !forced_cache) {
        LOG_WRN("%s: --moe mode=cache ignored: no layer of this model has the gate, up and down expert tensors the expert cache holds: "
                "the model runs the stock placement\n", __func__);
    }
    // GPUs that share system RAM (integrated: Radeon 780M, Strix Halo): the expert cache would copy experts from RAM to the same RAM every miss. Stock
    // placement instead: the weights stay where they are and what the GPU's share cannot hold runs on the CPU over the same memory (780M ROCm, Qwen3.6 35B:
    // 7.8 t/s decode with the cache planned against Vulkan's 18.3 without one)
    // Measured, not by device type: the cache pays only where a GPU's own
    // memory is clearly faster than RAM. 2x: a shared-RAM GPU's copy can read a bit above the CPU's RAM read rate (it drives the memory harder than half the CPU
    // threads), discrete cards are 3-15x. Without a measurement (state off) the device type decides.
    const double ram_gbs = llama_moe_ram_read_gbs_fork();
    double best_vram = 0.0;
    for (ggml_backend_dev_t d : g_gpu_used) { best_vram = std::max(best_vram, llama_moe_vram_gbs_fork(d)); }
    const bool measured = ram_gbs > 0.0 && best_vram > 0.0;
    // a discrete card's memory is never system RAM: the measurement can only clear an integrated GPU that reads fast, never mark a discrete one shared. Under
    // contention (24 servers on 2 cards) the copy probe read a 3090 at 27-39 GB/s against RAM 19-20 and sent the cell to stock placement, which then
    // failed its 11.4 GB CPU buffer under the commit cap
    // only for a model that fits RAM: past RAM the stock placement reads the whole model into a CPU buffer and fails (the 8 GB laptop 780M Ergo); the cache path
    // keeps its hot experts in the RAM pool and reads the rest from the SSD into evicted blocks, the same two tiers as a discrete card
    const bool fits_ram = model_size + ((size_t) 4 << 30) <= std::min(common_ram_available(true), common_cgroup_room());
    const bool shared_ram = !forced_cache && n_gpu > 0 && g_gpu_shared_only && (!measured || best_vram < 2.0 * ram_gbs) && fits_ram;
    if (!forced_cache && n_gpu > 0 && g_gpu_shared_only && !fits_ram) {
        decide_fork("placement", "expert cache on a GPU that shares system RAM", string_format("model %.1f GiB does not fit RAM: hot experts in the RAM pool, the rest read from the SSD", model_size / 1073741824.0));
    }
    g_shared_ram_place = shared_ram;
    if (shared_ram) {
        decide_fork("placement", "stock (GPU memory not faster than RAM)", measured
            ? string_format("fastest GPU memory %.1f GB/s against RAM read %.1f GB/s (< 2x): no expert cache, it would copy RAM to RAM", best_vram, ram_gbs)
            : std::string("every GPU in use shares system RAM (not measured): no expert cache, it would copy RAM to RAM"));
    }
    // can the cache fit at all? Its slots come after the non-expert weights, the KV cache and the compute buffers; when those alone do not fit in the free VRAM
    // there is no cache to measure (GLM 3.0-bit on one 3090 with 10.9 GiB free: out of memory)
    const size_t expert_bytes = common_model_expert_bytes(params.model.path);
    const size_t cache_need   = expert_bytes && model_size > expert_bytes ? model_size - expert_bytes + ((size_t) 3 << 29) + ((size_t) n_gpu << 28) : 0; // + 1.5 GiB + 0.25 GiB per GPU
    // the pool always, also for a model that fits the VRAM (common/moe-place-fork.h); the stock branch below runs a model that fits with --moe off or that the cache cannot hold
    const moe_place place = moe_place_pick(n_gpu, shared_ram, f, cacheable, (double) cache_need, (double) vram_free, model_size + reserve <= vram_free);
    // the ring floor: one layer of experts in 8 chunks (the most cs_pick tries before wider ones). shortcut: block_count counts dense layers too, so the
    // floor is low on a model with leading dense layers; a draft that passes here and still starves the ring hits the pool's own assert
    g_place_cache_need = place.cache ? (double) cache_need : 0.0;
    g_place_vram_free  = place.cache ? (double) vram_free  : 0.0;
    g_place_ring_min   = place.cache && n_phys > 0 ? (double) expert_bytes / n_phys / 8.0 : 0.0;
    if (n_gpu == 0 || shared_ram || (!place.cache && model_size + reserve <= vram_free)) {
        COM_DBG("MoE model (%.1f GiB) fits free VRAM (%.1f GiB on %d GPUs), no expert cache\n",
            model_size / 1073741824.0, vram_free / 1073741824.0, n_gpu);
        if (n_gpu > 0 && common_autotune_on(params)) {
            const bool in_ram = model_size + reserve > vram_free;   // stock placement of a model past the free VRAM: its experts run from RAM
            uint32_t ub = 0, ub_split = 0;   // ub_split: the split's micro-batch when the estimate already probed it
            bool one_card = false;
            // fork: a model that fits one card runs on it (fits_one_card_pick); kept only when that card's pass probe finds a pass above the smallest one.
            // Only without -ts/-dev and when the counted GPUs are the loader's device list (no card seen twice), so the split index is the loader's index.
            bool user_ts = false;
            for (size_t i = 0; i < llama_max_devices(); ++i) { user_ts = user_ts || params.tensor_split[i] != 0.0f; }
            size_t n_gpu_dev = 0;
            std::vector<std::string> gpu_ids;   // a card two backends see (CUDA0 and Vulkan0, same PCI id) counts once, as the loader and g_gpu_used count it: counted twice,
                                                // a CUDA+Vulkan release never took the one-card pick (Inkling 2 ran split over 2 cards where the CUDA build ran one)
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                if (!ggml_backend_dev_is_gpu(d)) { continue; }
                ggml_backend_dev_props pr;
                ggml_backend_dev_get_props(d, &pr);
                if (pr.device_id && std::find(gpu_ids.begin(), gpu_ids.end(), std::string(pr.device_id)) != gpu_ids.end()) { continue; }
                if (pr.device_id) { gpu_ids.push_back(pr.device_id); }
                n_gpu_dev++;
            }
            if (n_gpu > 1 && !in_ram && !user_ts && params.split_mode != LLAMA_SPLIT_MODE_TENSOR && params.devices.empty() && n_gpu_dev == g_gpu_used.size() && g_gpu_used.size() <= llama_max_devices()) {
                std::vector<size_t> card_free;
                for (ggml_backend_dev_t d : g_gpu_used) { size_t f = 0, t = 0; ggml_backend_dev_memory(d, &f, &t); card_free.push_back(f); }
                int pick = fits_one_card_pick(model_size, (size_t) 1 << 30, card_free.data(), (int) card_free.size());
                if (pick >= 0) { pick = fits_one_card_pick(model_size, (size_t) 1 << 30, card_free.data(), (int) card_free.size(), common_card_rates_fork().data()); }
                place_start line = { false, "", "" };
                if (pick >= 0) {   // one card or the layer split: this start's estimate decides (place_start_pick); nothing earlier starts measured is read
                    common_params ps = params;   // the split as it would load: its micro-batch first, the fit sees it
                    ub_split = common_fits_ubatch(ps, false);
                    if (params.ubatch_user) { ub_split = std::min<uint32_t>(ub_split, params.n_ubatch); }
                    ps.n_ubatch = ub_split;
                    ps.n_batch  = std::max<uint32_t>(ps.n_batch, 2 * ub_split);
                    if (ps.n_ctx > 0) { ps.n_batch = std::min<uint32_t>(ps.n_batch, std::max<uint32_t>(ps.n_ctx, ub_split)); }
                    place_est_in in;
                    in.host_bytes = place_split_host_bytes(ps);
                    in.used_share = n_expert_used > 0 ? (double) n_expert_used / n_expert : 1.0;
                    in.ram_gbs = ram_gbs;
                    in.link_gbs = 0;
                    for (ggml_backend_dev_t d : g_gpu_used) { const double l = llama_moe_link_gbs_fork(d); in.link_gbs = in.link_gbs > 0 ? std::min(in.link_gbs, l) : l; }
                    in.pass_tokens = ub_split;
                    in.passes_per_call = std::max(1.0, (double) ps.n_batch / ub_split);
                    in.n_cards = (int) g_gpu_used.size();
                    line = place_start_pick(in, moe_auto_est_prompt(params), moe_auto_est_gen(params));
                    if (!line.one) { decide_fork("placement", line.label, line.why); }
                }
                if (line.one) {
                    params.devices = { g_gpu_used[pick], nullptr };   // that card alone, as -dev: other visible cards would still join the dense/expert split
                    const uint32_t ub1 = common_fits_ubatch(params, false);
                    if (ub1 > 512) {
                        ub = ub1;
                        one_card = true;
                        decide_fork("placement", line.label, string_format("%s: model %.1f GiB fits the card's %.1f GiB free (pass %u there); %s; no expert cache: %s",
                            ggml_backend_dev_name(g_gpu_used[pick]), model_size / 1073741824.0, card_free[pick] / 1073741824.0, ub1, line.why.c_str(), place.why.c_str()));
                    } else {
                        LOG_INF("%s: placement one card dropped: the card's pass probe found no pass above 512 tokens, the layer split runs (%s)\n", __func__, line.why.c_str());
                        params.devices.clear();
                    }
                }
                if (pick >= 0) { place_fusions_pick(); }
            }
            if (!ub && ub_split && !one_card) { ub = ub_split; }   // the estimate probed the split's micro-batch already (same params)
            if (!ub) { ub = common_fits_ubatch(params, in_ram); }
            if (params.ubatch_user) { ub = std::min<uint32_t>(ub, params.n_ubatch); }   // -ub is a clamp on the largest micro-batch, not a fixed size (dense ubatch sweep)
            params.n_batch  = std::max<uint32_t>(params.n_batch, 2 * ub);
            if (params.n_ctx > 0) { params.n_batch = std::min<uint32_t>(params.n_batch, std::max<uint32_t>(params.n_ctx, ub)); }
            params.n_ubatch = ub;
            if (!shared_ram && !one_card) { decide_fork("placement", "fits VRAM (stock)", string_format("model fits the free VRAM (%.1f GiB), no expert cache: %s", vram_free / 1073741824.0, place.why.c_str())); }
            const char * why = in_ram ? "experts in RAM: largest pass up to min(context, 16384) whose compute buffer is at most half of the free VRAM left beside the other weights"
                                      : "model fits the VRAM: largest pass up to min(context, 16384) whose compute buffer is at most half of the free VRAM";
            decide_fork("ubatch", std::to_string(ub), why);
            LOG_INF("%s: ubatch %u: %s\n", __func__, ub, why);
        }
        return;
    }

    bool use_cache = true;
    g_moe_auto_user_ts = false;
    for (size_t i = 0; i < llama_max_devices(); ++i) { g_moe_auto_user_ts = g_moe_auto_user_ts || params.tensor_split[i] != 0.0f; }
    {
        const std::string path = moe_auto_path(params, model_size, n_gpu, vram_max);
        if (f == "retest") { std::string sec, pre; moe_auto_split(path, sec, pre); llama_state_erase(sec.c_str(), pre.c_str()); }
        moe_auto_rec st, ca;
        std::string decided;
        moe_auto_read(path, st, ca, decided);
        g_moe_auto_vram_free = vram_free;
        // the placement is a rule, not a comparison of stored per-token times (the same
        // build on the same model landed on stock on some starts and on the cache on others).: a remembered failed start no longer decides either
        // (another process's out of memory locked a rented 5090 on stock, 8 t/s instead of 40); the failure is still written (failed_mib), nothing reads it.:
        // the rule (moe_place_pick) runs the cache also for a model that fits or is near the fit line, where a
        // static rule ran stock, and with autotune off, where prompts of 3000 tokens or more ran stock.
        const std::string mode = place.cache ? "cache" : "stock";
        if (common_autotune_on(params) && f != "stock" && f != "cache") {
            g_moe_auto_file = path;   // the run is still recorded (for the failed-start memory and for reading by hand), never read to decide
            g_moe_auto_mode = mode;
        }
        decide_fork("placement", mode, place.why);
        LOG_INF("%s: MoE placement: %s (%s; model %.1f GiB; --moe off runs stock by hand; %s)\n", __func__, mode.c_str(), place.why.c_str(),
            model_size / 1073741824.0, path.c_str());
        use_cache = place.cache;
        g_moe_place_stock = !place.cache;
        // dense spill (moe_spill_from): the cache cannot fit only because of the dense weights: the last layers' dense part in RAM, the cache runs
        if (!place.cache) {
            LOG_WRN("%s: dense spill check: cacheable %d, GPUs %d, shared RAM %d, mode '%s', need %.1f GiB, free VRAM %.1f GiB\n", __func__, (int) cacheable, n_gpu,
                    (int) shared_ram, f.c_str(), cache_need / 1073741824.0, vram_free / 1073741824.0);
        }
        if (!place.cache && cacheable && n_gpu > 0 && !shared_ram && f != "stock" && cache_need > vram_free) {
            const std::vector<double> dl = common_model_dense_per_layer(params.model.path);
            const double fixed = (double) (((size_t) 3 << 29) + ((size_t) n_gpu << 28));   // KV and compute buffers, as cache_need counts them
            double non_layer = (double) (model_size - expert_bytes) - [&] { double t = 0; for (double x : dl) { t += x; } return t; }();   // output, norms
            // the pool's least: a stream ring, not a whole layer (Ergo: 4 GiB of experts a layer against 6.9 GiB free left no room and the spill never ran on the 8 GB laptop)
            // --moe spill-hold=1 (dense_passes): room for one whole layer of experts, so a layer-major prompt holds the layer over its
            // chunks (Ergo 8g, p1f: a 4.43 GB layer did not fit, 36 chunks copied it 36 times, 41 s a layer); with no room left beside it every layer's dense spills
            // default on (Ergo 8g p1m 104-126 ms a token held against 246-261 without; Qwen3.6 at 1.9-2.0 GB the hold was in the best group of every
            // wave); spill-hold=0 = the stream ring. Unset and a whole layer does not fit even with every dense weight out: the stream ring (K3-size layers)
            const char * sh = llama_moe_get_opt("spill-hold");
            const bool hold_set = sh != nullptr;
            const double layer_exps = (double) expert_bytes / std::max<size_t>(1, dl.size());
            const double ring_least = std::min(layer_exps, (double) ((size_t) 1 << 30));
            bool hold = hold_set ? atoi(sh) != 0 : true;
            const double fixed_least = (double) (((size_t) 1 << 29) + ((size_t) n_gpu << 27));   // the KV and buffers' least: the first reserve shrinks the micro-batch to the card
            if (hold && !hold_set && (double) vram_free - fixed_least - layer_exps <= 0) { hold = false; }
            const double expert_least = hold ? layer_exps : ring_least;
            LOG_WRN("%s: dense spill: %s (a layer of experts %.2f GiB%s)\n", __func__, hold ? "hold one whole layer of experts" : "stream ring",
                    layer_exps / 1073741824.0, hold_set ? ", --moe spill-hold" : ", default");
            double room = (double) vram_free - fixed - std::max(0.0, non_layer) - expert_least;
            // short of room: the output weight goes to RAM too (a prompt
            // pass computes the logits of one row; Qwen3.6 35B on 2.0 GiB: 0.5 GiB of it was all the "outside the layers" that made the spill refuse)
            bool spill_out = false;
            if (room <= 0) {
                const double out_b = (double) common_model_tensor_bytes(params.model.path, [](const char * name) { return strcmp(name, "output.weight") == 0; });
                if (out_b > 0) { spill_out = true; non_layer -= out_b; room = (double) vram_free - fixed - std::max(0.0, non_layer) - expert_least; }
            }
            // all dense spills, the stream ring (or held layer) still fits. The last resort is judged on the KV and buffers' least (0.5 GiB + 0.125 a GPU), not
            // the 1.75 GiB guess: the first reserve shrinks the micro-batch to the card (a 2048-wide model at 1.2 GiB went to the fork-off fallback, q36p)
            if (room <= 0 && (double) vram_free - fixed_least - std::max(0.0, non_layer) - expert_least > 0) { room = 1.0; }
            // holding: no layer keeps its dense on the card. The fixed 1.75 GiB is a guess and the pool's own lend and KV come out of the same room (Ergo 8g p1r:
            // output.weight to RAM left 1.2 GiB, layers 0-1 kept theirs, the held layer came out 1098 MiB short and layer-major copied its 4.43 GB once per chunk:
            // 7 copies, ~25 s a layer)
            if (hold && room > 1.0) { room = 1.0; }
            const int k = moe_spill_from(dl, room);
            LOG_WRN("%s: dense spill: %zu layers, %.1f GiB of dense weights in them, room %.1f GiB: spill from layer %d\n", __func__, dl.size(),
                    [&] { double t = 0; for (double x : dl) { t += x; } return t / 1073741824.0; }(), room / 1073741824.0, k);
            if (dl.empty() || room <= 0) {
                LOG_WRN("%s: dense spill: not possible: %.1f GiB free VRAM, %.1f GiB of KV and buffers, %.1f GiB outside the layers, %.1f GiB for the stream ring\n", __func__,
                        vram_free / 1073741824.0, fixed / 1073741824.0, std::max(0.0, non_layer) / 1073741824.0, expert_least / 1073741824.0);
            }
            if (!dl.empty() && k < (int) dl.size() && room > 0) {
                std::string pat = "^blk\\.(";
                for (int il = k; il < (int) dl.size(); ++il) { pat += (il > k ? "|" : "") + std::to_string(il); }
                // the router stays on the card (a few MiB a layer): the expert cache runs only layers whose router is there ("moe-cache: OFF, no expert layer can be
                // cached: 63 with the router on the host", Ergo spill from layer 0, p1g; spilled layers 9-63 of p1f ran their experts on the CPU for the same reason)
                pat += ")\\.(?!ffn_gate_inp|exp_probs_b)";
                static std::vector<std::string> keep;   // the override keeps a pointer to its pattern
                keep.push_back(pat);
                auto & tbo = params.tensor_buft_overrides;
                tbo.insert(std::find_if(tbo.begin(), tbo.end(), [](const auto & o) { return o.pattern == nullptr; }),
                        llama_model_tensor_buft_override{ keep.back().c_str(), ggml_backend_cpu_buffer_type() });
                if (spill_out) {
                    tbo.insert(std::find_if(tbo.begin(), tbo.end(), [](const auto & o) { return o.pattern == nullptr; }),
                            llama_model_tensor_buft_override{ "^output\\.weight$", ggml_backend_cpu_buffer_type() });
                    LOG_WRN("%s: dense spill: output.weight stays in RAM too (no room beside the KV and buffers)\n", __func__);
                }
                use_cache = true; g_moe_place_stock = false;
                decide_fork("placement", "cache, dense spill", string_format("the dense weights of layers %d-%zu (%.1f GiB) stay in RAM, layers 0-%d keep theirs on the "
                        "card (%.1f GiB of room beside %.1f GiB of KV and buffers and one layer's experts): prompt passes take the spilled dense part to the card, decode "
                        "runs it on the CPU", k, dl.size() - 1, [&] { double t = 0; for (size_t i = k; i < dl.size(); ++i) { t += dl[i]; } return t / 1073741824.0; }(),
                        k - 1, room / 1073741824.0, fixed / 1073741824.0));
                // layer moving (the same calculated trigger as for a model without experts): the first layers' dense weights come to the card for
                // an answer, where a stream ring's least is all the experts need beside them, and leave for a prompt (llama-moecache-fork.cpp expert_tensors_start).
                // --moe expert-dense-entries=0: they stay in RAM; --moe expert-dense-layers=N: that many layers
                const char * ee = llama_moe_get_opt("expert-dense-entries");
                const double room_move = expert_entries_room((double) vram_free, fixed_least, non_layer, ring_least);
                std::vector<double> parts = dl;   // the output matrix, when it waits in RAM too, comes behind the last layer
                if (spill_out) { parts.push_back((double) common_model_tensor_bytes(params.model.path, [](const char * name) { return strcmp(name, "output.weight") == 0; })); }
                const int k_move = expert_entries_auto(ee && atoi(ee) == 0, k, moe_spill_from(parts, room_move));
                if (k_move > 0 && !llama_moe_get_opt("expert-dense-layers")) {
                    llama_moe_set_opt("expert-dense-layers", std::to_string(k_move).c_str());
                    decide_fork("placement", "dense weights move", string_format("the dense weights of layers %d-%d (%.1f GiB) come to the card for an answer and leave "
                            "for a prompt: they fit beside %.1f GiB of KV and buffers and a stream ring's least (%.1f GiB); --moe expert-dense-entries=0: they stay in RAM",
                            k, k_move - 1, [&] { double t = 0; for (int i = k; i < k_move; ++i) { t += parts[i]; } return t / 1073741824.0; }(), fixed_least / 1073741824.0,
                            ring_least / 1073741824.0));
                }
            }
        }
        if (const char * ds = llama_moe_get_opt("dense-stream"); ds && strcmp(ds, "0") != 0 && use_cache && place.cache && !shared_ram && n_gpu > 0) {
            const std::vector<double> dl = common_model_dense_per_layer(params.model.path);
            const int n = strcmp(ds, "all") == 0 ? (int) dl.size() : atoi(ds);
            std::string pat, which;
            double out_b = 0;
            for (int il = 0; il < (int) dl.size(); ++il) {
                if (dense_streams(il, (int) dl.size(), n)) { which += (which.empty() ? "" : "|") + std::to_string(il); out_b += dl[il]; }
            }
            if (!which.empty()) {
                static std::string keep;   // the override keeps a pointer to its pattern
                // large plain products only: a matrix a head (k_b, v_b), the small projections in front of the heads, norms and the router stay on the card
                keep = "^blk\\.(" + which + ")\\.(attn_(q|k|v|qkv|q_b|gate|output)|ffn_((up|gate|down)(_shexp)?|routed_down|routed_up))\\.weight$";
                auto & tbo = params.tensor_buft_overrides;
                tbo.insert(std::find_if(tbo.begin(), tbo.end(), [](const auto & o) { return o.pattern == nullptr; }),
                        llama_model_tensor_buft_override{ keep.c_str(), ggml_backend_cpu_buffer_type() });
                decide_fork("dense_stream", which, string_format("the matrices beside the experts in these layers (at most %.1f GiB) wait in RAM and go to their card ahead of each product, for an answer too (--moe dense-stream=%s)", out_b / 1073741824.0, ds));
            }
        }
        llama_moe_decision_fork("stage", "placement decided", "");
        if (!g_moe_auto_mode.empty()) {
            ggml_set_abort_callback(moe_auto_abort_cb);   // a decision that is recorded may also be recorded as failed
            if (!g_moe_log_on) { ggml_log_get(&g_moe_log_prev, &g_moe_log_prev_ud); ggml_log_set(moe_auto_log_cb, nullptr); g_moe_log_on = true; }
        }
    }

    // stock placement (the model fitter places layers): only the expert cache and what exists for it stays off (experts on the
    // CPU, repack disabled, cache slots, the big prompt batch that its uploads want); pinned weights and the thread choice stay
    if (use_cache) {
        // one card or the layer split for a model that fits one card: this start's estimate (moe_cards_estimate, common/moe-place-fork.h)
        if (g_gpu_used.size() > 1 && !g_moe_auto_user_ts && params.split_mode != LLAMA_SPLIT_MODE_TENSOR && params.devices.empty()) {
            std::vector<size_t> card_free;
            for (ggml_backend_dev_t d : g_gpu_used) { size_t fr = 0, t = 0; ggml_backend_dev_memory(d, &fr, &t); card_free.push_back(fr); }
            int pick = fits_one_card_pick(model_size, (size_t) 1 << 30, card_free.data(), (int) card_free.size());
            if (pick >= 0) {
                const std::vector<double> card_rate = common_card_rates_fork();
                pick = fits_one_card_pick(model_size, (size_t) 1 << 30, card_free.data(), (int) card_free.size(), card_rate.data());
                // shortcut: the split as two cards, the first one's share of the slots by free VRAM (the loader's rule=mem); more cards count as two, upgrade for 3+ card boxes
                const int n_slot = n_phys + std::max(0, loop_n - 1) * std::max(0, loop_e - loop_s);
                const double f0 = (double) card_free[0] / std::max<double>(1.0, (double) (card_free[0] + card_free[1]));
                const moe_loop_path lp = moe_loop_cross(n_phys, loop_s, loop_e, loop_n, (int) std::lround(n_slot * f0));
                moe_cards_in in;
                in.pass_tokens     = params.ubatch_user ? params.n_ubatch : (llama_moe_get_opt("pass-ceil") && atoi(llama_moe_get_opt("pass-ceil")) >= 512 ? (uint32_t) atoi(llama_moe_get_opt("pass-ceil")) : 16384);   // the cache path's largest pass (lowered per request by its pass plan)
                in.passes_per_call = 2;                                              // n_batch = 2 x the pass (below)
                // the micro-batch pipeline as llama_context decides it at the cache's start (src/llama-pipe-fork.h): the model fits one card, so on the split every
                // card holds its layers' experts; --moe pipe-stock=0 turns it off (the room for the whole context is checked there, after the load)
                in.pipe            = [] { const char * e = llama_moe_get_opt("pipe-stock"); return !e || atoi(e) != 0; }();
                in.n_cards         = (int) g_gpu_used.size();
                in.bounds          = lp.bounds;
                in.cross           = lp.cross;
                in.act_bytes       = 4.0 * n_embd;
                for (ggml_backend_dev_t d : g_gpu_used) { const double l = llama_moe_link_gbs_fork(d); in.link_gbs = in.link_gbs > 0 ? std::min(in.link_gbs, l) : l; }
                for (ggml_backend_dev_t d : g_gpu_used) { const double r = llama_gpu_res_us_fork(d) / 1000; in.res_ms = std::max(in.res_ms, r > 0 ? r : -1.0); }
                in.layer_exp_bytes = n_phys > 0 ? (double) common_model_tensor_bytes(params.model.path, [](const char * n) { return strstr(n, "_exps") != nullptr; }) / n_phys : 0.0;
                in.used_share      = n_expert_used > 0 ? (double) n_expert_used / n_expert : 1.0;
                // the cards' compute rates (the GPU probe: this process's, else the card's stored probe section) and one card's prompt time from them: the weight
                // bytes a token multiplies (the dense ones but the embedding and the output, the used share of the experts) over the fastest card's rate
                // (Qwen3.6: 1.87 GB a token / 1.3e13 = 0.14 ms, measured 0.146 on one 3090); the layer shares as the split takes them (free VRAM)
                in.rate = card_rate;
                const double rmax = *std::max_element(card_rate.begin(), card_rate.end());
                in.share = { f0, 1.0 - f0 };
                in.share.resize(g_gpu_used.size(), 0.0);   // shortcut: more cards count as two (the slots above), upgrade for 3+ card boxes
                const double dense_b = (double) common_model_tensor_bytes(params.model.path, [](const char * n) {
                    return strstr(n, "_exps") == nullptr && strstr(n, "token_embd") == nullptr && strncmp(n, "output", 6) != 0; });
                const double tok_b = dense_b + in.used_share * in.layer_exp_bytes * n_phys;
                in.p1 = rmax > 0 && tok_b > 0 ? tok_b / rmax * 1e3 : -1.0;
                const double n_p = moe_auto_est_prompt(params), n_g = moe_auto_est_gen(params);
                const moe_cards_est e = moe_cards_estimate(in, n_p, n_g);
                g_cards_in = in; g_cards_one = e.one; g_cards_set = true;
                if (e.one) { params.devices = { g_gpu_used[pick], nullptr }; }   // that card alone, as -dev: other visible cards would still join the dense/expert split
                decide_fork("cards", e.one ? std::string("one card (estimated): ") + ggml_backend_dev_name(g_gpu_used[pick]) : std::string("layer split (estimated)"), e.why);
            }
        }
        // the expert cache's fusions (Qwen3.8 IQ4_XS 12k/4k on two cards: fusions on 15.23-15.37 o/s, off 15.84)
        if (!g_gpu_used.empty()) { place_fusions_pick(); }
        auto & tbo = params.tensor_buft_overrides;
        tbo.insert(std::find_if(tbo.begin(), tbo.end(), [](const auto & o) { return o.pattern == nullptr; }), llm_ffn_exps_cpu_override());
        params.no_extra_bufts    = true;
        params.n_moe_cache_slots = -1;
        // KV growth (fork/docs/kv-grow.md) is the default whenever the experts stream from RAM: the KV lives in the expert pool behind the compute lend, grows by the
        // model's step, and takes no VRAM that a context nobody asked for would hold. A run that fits in VRAM keeps the calculated static context (growth only adds a fixed
        // ~0.5 s there). --moe kv-tail=0 turns it off.
        common_kv_tail_default(params);
    }
    // the default context is set before the micro-batch below, which takes the context as its maximum. Set after it (as earlier), a run without -c
    // got the batch size instead: passes of 2048 tokens, Qwen3.8-Flash-Next 8k prompt in 4 passes at 798 prompt t/s where one pass gives 1201
    llama_moe_set_opt("kv-ctx-given", (params.n_ctx != 0 && params.n_predict < 0) ? "1" : "0");   // --moe kv-tail=1: an explicit -c caps the length of a request (prompt + answer), nothing is reserved for it; with -n present -n bounds the answer and -c is not applied
    if (params.n_ctx == 0) {
        const uint32_t fit_ctx = common_auto_ctx(params);
        llama_moe_set_opt("kv-budget-ctx", std::to_string(fit_ctx).c_str());   // the context the cache gets when the tail layout is declined (llama_context)
        llama_moe_decision_fork("stage", "context size decided", "");
        params.n_ctx = fit_ctx ? fit_ctx : 17408; // ponytail: autofit would grow KV to n_ctx_train and starve the cache; -c N for more (17408 = the 16294-token "12k" benchmark prompt + 1k answer; with --moe kv-tail=1 there is no default at all)
    }
    if (common_autotune_on(params)) {
        uint32_t ub;
        // Experts in RAM: every prompt pass uploads all of them (4.1 s on full GLM 3.0-bit, about 2400 tokens' worth of compute), so a bigger pass amortizes the
        // upload until the per-token compute starts to rise (full models, 12k prompt: GLM 4096 -> 476 prompt tokens/s, 8192 -> 572, 12416 -> 573; MiMo 469 -> 599; compute-only
        // models peak at 2048-4096). The compute alias lends the pool's blocks to the graph, so the big maximum costs no cache while decoding; the per-prompt
        // rule (llama_moe_cache_prefill_ubatch_fork) then splits the prompt into equal passes up to this maximum, and the shrink-to-fit in the context lowers it
        // when the pool cannot lend the graph. Without the alias (--moe alias=0, pool=0, router prediction on) the old chooser below weighs the compute buffer against the cache.
        const char * o_alias = llama_moe_get_opt("alias");
        const char * o_pool  = llama_moe_get_opt("pool");
        const char * o_ppool = llama_moe_get_opt("pred-pool");   // the predictor keeps the block pool (the alias works as without it); --moe pred-pool=0: the old per-layer layout
        const bool   alias_ok = use_cache && (params.n_moe_predict <= 0 || !o_ppool || atoi(o_ppool) != 0) && (!o_alias || atoi(o_alias) != 0) && (!o_pool || atoi(o_pool) != 0);
        if (alias_ok) {
            // no fixed size: the best pass differs per model (12.4k prompt, full models: GLM flat from 8192 to 12416, MiMo 12416 +28% over 8192, Qwen3.8 8192).
            // The maximum is the context; the context's shrink-to-fit halves it until the pool can lend the graph, and the per-prompt rule picks equal passes under it.
            ub = params.n_ctx > 0 ? params.n_ctx : params.n_batch;
            ub = std::max<uint32_t>(512, ub);
            // cap: a pass as long as a big context makes the attention masks of some models grow with its square (GLM-5.3-Flash at -c 140000: the memory fit asked for
            // 432 GB and the server died before loading). Gains flatten from 8192 to 12416 tokens anyway; the per-prompt rule makes equal passes under this maximum.
            // --moe pass-ceil=N: this ceiling forced to N tokens for a sweep (the default stays 16384 until a calculated load ceiling replaces it)
            const char * o_ceil = llama_moe_get_opt("pass-ceil");
            const uint32_t ceil_ub = o_ceil && atoi(o_ceil) >= 512 ? (uint32_t) atoi(o_ceil) : 16384;
            ub = std::min<uint32_t>(ub, ceil_ub);
            decide_fork("ubatch", std::to_string(ub), "experts stream from RAM, the compute alias lends the graph (maximum = context, lowered to what the pool can lend)");
            LOG_INF("%s: ubatch %u: experts stream from RAM, the compute alias lends the graph (maximum = context, lowered to what the pool can lend; prompt passes are sized per request)\n", __func__, ub);
        } else {
            ub = common_auto_ubatch(params);
        }
        if (params.ubatch_user && params.n_ubatch < ub) {   // -ub clamps the micro-batch the auto rules chose (it never raises it): a sweep of the largest pass per card (4k, 8k, 16k)
            decide_fork("ubatch", std::to_string(params.n_ubatch), string_format("clamped by -ub from %u", ub));
            LOG_INF("%s: ubatch %u: clamped by -ub (the automatic maximum was %u)\n", __func__, params.n_ubatch, ub);
            ub = params.n_ubatch;
        }
        params.n_batch  = std::max<uint32_t>(params.n_batch, 2 * ub);   // a decode call carries several passes: equal passes are computed from the call's token count
        if (params.n_ctx > 0) {
            params.n_batch = std::min<uint32_t>(params.n_batch, std::max<uint32_t>(params.n_ctx, ub));
        }
        // fork (--moe layer-major): the call is the unit that streams each layer's experts once, so one call carries the whole prompt. Two calls of 6912 tokens
        // (n_batch 2 x a 4096-token pass) uploaded the expert set twice for a 13.8k prompt (the 8 GB laptop 4060 8 GB, Qwen3.8)
        // unset: on where the context's default runs layer by layer (llama-context.cpp, lm_size -2: qwen4exp and mimo2 when the drives hold experts); a call
        // of the whole prompt costs nothing there when the default keeps passes (the call is planned into equal passes)
        const char * lm_opt = llama_moe_get_opt("layer-major");
        const bool lm_dflt = lm_opt == nullptr && [&] {
            gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
            gguf_context * g = gguf_init_from_file(params.model.path.c_str(), gp);
            if (!g) { return false; }
            const int64_t id = gguf_find_key(g, "general.architecture");
            const std::string a = id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING ? gguf_get_val_str(g, id) : "";
            gguf_free(g);
            // the archs whose builders run the FFN halves (llama-context.cpp lm_arch): Ergo 8g q8b, the default walked a 15.8k prompt as 2 calls of 7936, so the
            // experts went up twice (73.6 ms a token against 59.6 forced, one call)
            return llama_arch_layer_major_fork(a.c_str());   // one list (llama-arch.cpp): every arch whose builders take a layer window
        }();
        if (lm_dflt || (lm_opt && strcmp(lm_opt, "0") != 0)) {
            // not params.n_ctx: here it is the fit's starting context (8192 on the 8 GB laptop), the KV grows per request; the context clamps n_batch to its own n_ctx
            params.n_batch = std::max<uint32_t>(params.n_batch, 65536u);   // shortcut: a prompt over 64k tokens takes two calls
        }
        if (const char * cap = getenv("LLAMA_FORK_UB_CAP")) {   // set by moe_auto_abort_cb: the previous start of this process ran out of memory at this size
            ub = std::max<uint32_t>(128, std::min<uint32_t>(ub, (uint32_t) atoi(cap)));
            params.n_batch = std::min<uint32_t>(params.n_batch, std::max<uint32_t>(2 * ub, 512));
            LOG_WRN("%s: micro-batch capped to %u after an out-of-memory start\n", __func__, ub);
        }
        g_moe_auto_ub_auto = ub;
        params.n_ubatch = ub;
    }
    // no core is left per GPU any more (the OS runs thousands of threads anyway; the GPU and upload threads share the cores), and the
    // decode search starts on every hardware thread and steps down if fewer are faster (common_init_result, llama_context::thread_tune_feed)
    // resource saturator: compute threads on physical cores only (SMT siblings add no memory bandwidth), filled L3 domain
    // by domain so each domain's threads compute its rows (GGML_MOE_CCX_SPLIT), leaving each domain's highest core to its
    // L3 prefetch thread. Linux sysfs / Windows GetLogicalProcessorInformationEx; only without a user CPU mask (LLAMA_AUTO_PLACE=1).
    // ponytail: no NUMA-node awareness yet, Windows processor group 0 only
    if (!params.cpuparams.mask_valid && params.cpuparams.auto_threads && llama_moe_get_opt("auto-place") && atoi(llama_moe_get_opt("auto-place")) != 0) {
        std::vector<std::vector<int>> dom; // physical cores (first SMT thread) per L3 domain
#if defined(_WIN32)
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
        std::vector<char> buf(len);
        if (len && GetLogicalProcessorInformationEx(RelationAll, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
            std::vector<KAFFINITY> l3, cores; // processor group 0 only (<= 64 logical CPUs)
            for (DWORD off = 0; off < len; ) {
                auto * e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
                if (e->Relationship == RelationCache && e->Cache.Level == 3 && e->Cache.GroupMask.Group == 0) { l3.push_back(e->Cache.GroupMask.Mask); }
                if (e->Relationship == RelationProcessorCore && e->Processor.GroupMask[0].Group == 0) { cores.push_back(e->Processor.GroupMask[0].Mask); }
                off += e->Size;
            }
            for (KAFFINITY m : l3) {
                std::vector<int> d;
                for (KAFFINITY c : cores) {
                    if (c != 0 && (c & m) == c) { int b = 0; while (!((c >> b) & 1)) { ++b; } d.push_back(b); }
                }
                std::sort(d.begin(), d.end());
                if (!d.empty()) { dom.push_back(d); }
            }
            std::sort(dom.begin(), dom.end());
        }
#elif defined(__linux__)
        auto rd = [](const std::string & path) { std::ifstream f(path); std::string v; std::getline(f, v); return v; };
        auto parse = [](const std::string & list) {
            std::vector<int> r;
            std::stringstream ss(list);
            std::string part;
            while (std::getline(ss, part, ',')) {
                const size_t d = part.find('-');
                const int a0 = atoi(part.c_str()), b0 = d == std::string::npos ? a0 : atoi(part.c_str() + d + 1);
                for (int k = a0; k <= b0; ++k) { r.push_back(k); }
            }
            return r;
        };
        std::vector<std::string> seen;
        for (int cpu = 0; cpu < GGML_MAX_N_THREADS; ++cpu) {
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
            const std::string sib = rd(base + "/topology/thread_siblings_list");
            if (sib.empty()) { break; }
            const std::vector<int> sl = parse(sib);
            if (sl.empty() || sl[0] != cpu) { continue; }
            std::string l3 = rd(base + "/cache/index3/shared_cpu_list");
            auto it = std::find(seen.begin(), seen.end(), l3);
            if (it == seen.end()) { seen.push_back(l3); dom.emplace_back(); it = seen.end() - 1; }
            dom[it - seen.begin()].push_back(cpu);
        }
#endif
        const int n_dom = (int) dom.size();
        const int nt = params.cpuparams.n_threads;
        int avail = 0;
        for (auto & d : dom) { avail += std::max<int>(0, (int) d.size() - 1); }
        if (n_dom >= 1 && avail >= nt) {
            // nt threads over the domains, contiguous per domain: domain d gets threads [d*nt/D, (d+1)*nt/D)
            std::vector<int> places;
            for (int d = 0; d < n_dom; ++d) {
                const int want = (d + 1) * nt / n_dom - d * nt / n_dom;
                for (int i = 0; i < want && i < (int) dom[d].size() - 1; ++i) { places.push_back(dom[d][i]); }
            }
            if ((int) places.size() == nt) {
                for (auto * cp : { &params.cpuparams, &params.cpuparams_batch }) {
                    std::fill(std::begin(cp->cpumask), std::end(cp->cpumask), false);
                    for (int c : places) { cp->cpumask[c] = true; }
                    cp->mask_valid = true;
                    cp->strict_cpu = true;
                }
                // the static per-L3 row split only serves the L3 prefetch: alone it lost 19% on GLM (3700X, fixed rows
                // per thread lose the dynamic chunking's load balance), while pinning itself was neutral (21.73 vs 21.53)
                const char * l3pf = llama_moe_get_opt("l3-pf");
                if (!getenv("GGML_MOE_CCX_SPLIT") && l3pf && atof(l3pf) > 0) {
#if defined(_WIN32)
                    _putenv_s("GGML_MOE_CCX_SPLIT", std::to_string(n_dom).c_str());
#else
                    setenv("GGML_MOE_CCX_SPLIT", std::to_string(n_dom).c_str(), 0);
#endif
                }
                std::string pl;
                for (int c : places) { pl += " " + std::to_string(c); }
                LOG_INF("%s: %d compute threads on physical cores%s (%d L3 domains)\n", __func__, nt, pl.c_str(), n_dom);
            }
        }
    }
    {
        // with the KV at the pool's tail and no -c, n_ctx here is only the fallback for when the tail layout is declined: say what the request really gets
        const char * kt = llama_moe_get_opt("kv-tail"), * kg = llama_moe_get_opt("kv-ctx-given");
        const bool tail_ctx = kt && atoi(kt) != 0 && !(kg && atoi(kg) != 0);
        LOG_INF("%s: MoE model (%.1f GiB) exceeds free VRAM (%.1f GiB): experts in RAM + GPU expert cache, no repack, "
            "ctx %s, ubatch %d, threads %d (settings you pass win; the weights are pinned as far as the RAM reaches, see common_init_result)\n", __func__, model_size / 1073741824.0, vram_free / 1073741824.0,
            tail_ctx ? (std::string("per request up to the model maximum (KV grows in the pool; ") + std::to_string(params.n_ctx) + " only if the tail layout is declined)").c_str()
                     : std::to_string(params.n_ctx).c_str(),
            params.n_ubatch, params.cpuparams.n_threads);
    }
}

static const std::map<common_decision_type, std::string> COMMON_DECISION_TYPE_NAMES = {
    { COMMON_DECISION_TYPE_OPENJEV,        "openjev"       },
    { COMMON_DECISION_TYPE_LEV,            "lev"           },
    { COMMON_DECISION_TYPE_KEV,            "kev"           },
    { COMMON_DECISION_TYPE_NIMBLE,         "nimble"        },
    { COMMON_DECISION_TYPE_LAYA,           "laya"          },
    { COMMON_DECISION_TYPE_CLEF,           "clef"          },
    { COMMON_DECISION_TYPE_PPLX_DECIDER,   "pplx-decider"  },
    { COMMON_DECISION_TYPE_VLLM_DECISION2, "vllm-decision2" },
    { COMMON_DECISION_TYPE_VLLM_D3,        "vllm-d3"        },
    { COMMON_DECISION_TYPE_LFM2_D1,        "lfm2-d1"       },
    { COMMON_DECISION_TYPE_LFM2_D1_OMNI,   "lfm2-d1-omni"  },
    { COMMON_DECISION_TYPE_GRANITE_SWITCH, "granite-switch"},
    { COMMON_DECISION_TYPE_H2O_LIGHTNING,  "h2o-lightning" },
    { COMMON_DECISION_TYPE_NEMOTRON_DECISION, "nvidia-nemotron-decision" },
    { COMMON_DECISION_TYPE_MINICPM_OCR_JEV, "openbmb-minicpm-ocr-jev" },
    { COMMON_DECISION_TYPE_LFM3_D1,        "lfm3-d1"       },
    { COMMON_DECISION_TYPE_LFM3_D1_OMNI,   "lfm3-d1-omni"  },
    { COMMON_DECISION_TYPE_CLEF_OMNI,      "cloudflare-clef-omni" },
    // for future models, ALWAYS add org name prefix to avoid name collisions, e.g. "orgname-modelname"
};

static common_decision_type common_decision_type_from_string(const std::string & str) {
    for (const auto & pair : COMMON_DECISION_TYPE_NAMES) {
        if (pair.second == str) {
            return pair.first;
        }
    }
    return COMMON_DECISION_TYPE_UNKNOWN;
}

common_decision_type common_get_decision_type(const struct llama_model * model) {
    char buf[64];
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    const std::string key = std::string(buf) + ".decision.type";
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    return common_decision_type_from_string(buf);
}

common_gguf_info common_get_gguf_info(const std::string & fname) {
    common_gguf_info info;

    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    if (std::error_code ec; fname.find(',') != std::string::npos && !std::filesystem::exists(std::filesystem::u8path(fname), ec)) {
        return info; // the files of a picture model, one behind the other
    }

    gguf_context_ptr gguf_ctx(gguf_init_from_file_long_names(fname.c_str(), gguf_params)); // the server asks about picture models too
    if (!gguf_ctx) {
        return info; // missing or unreadable file
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return info; // no architecture in the metadata
    }
    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch.empty()) {
        return info;
    }

    const int64_t type_id = gguf_find_key(gguf_ctx.get(), (arch + ".decision.type").c_str());
    if (type_id < 0) {
        info.decision_type = COMMON_DECISION_TYPE_NONE;
    } else if (gguf_get_kv_type(gguf_ctx.get(), type_id) == GGUF_TYPE_STRING) {
        info.decision_type = common_decision_type_from_string(gguf_get_val_str(gguf_ctx.get(), type_id));
    }

    // same key and type as the model loader
    const int64_t ctx_id = gguf_find_key(gguf_ctx.get(), (arch + ".context_length").c_str());
    if (ctx_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), ctx_id) == GGUF_TYPE_UINT32) {
        info.n_ctx_train = gguf_get_val_u32(gguf_ctx.get(), ctx_id);
    }

    // same key as llama_model_chat_template(model, nullptr)
    info.has_chat_tmpl = gguf_find_key(gguf_ctx.get(), "tokenizer.chat_template") >= 0;

    info.is_enc_dec = gguf_find_key(gguf_ctx.get(), (arch + ".decoder_start_token_id").c_str()) >= 0;

    return info;
}

static bool g_fit_made_ts_fork = false;   // common_fit_made_ts_fork

void common_moe_cache_fit(common_params & params) {
    if (!params.moe_cache_fit) {
        return;
    }
    // once: a second load with the same params (e.g. the server after a sleep) keeps what was picked
    params.moe_cache_fit = false;

    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        LOG_WRN("%s: the MoE cache does not support tensor parallelism, nothing is changed\n", __func__);
        return;
    }

    constexpr int64_t MiB = 1024*1024;
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const std::vector<std::string> paths = params.model.get_paths();
    const auto & keep = params.moe_cache_fit_keep;

    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    // the memory that the model and its context need with the current params, without allocating it
    // mem has one entry per device, then the host
    struct measurement {
        std::vector<ggml_backend_dev_t> devs;
        common_device_memory_data_vec   mem;
        uint32_t n_expert = 0;
        // per device: what a draft context needs more if it cannot share the compute buffers of the main context, 0 if mem has it
        std::vector<int64_t> dft_own;
    };
    // a context size that is not given: --fit gives each sequence the context that the model was trained with, see common_fit_params
    // without --fit the sequences have it together, which is what a context of size 0 is measured with
    uint32_t n_ctx_fit = 0; // not known before the first measurement
    auto measure = [&](measurement & m) {
        uint32_t n_gpu_layers = 0;
        uint32_t n_skip       = 0;
        uint32_t n_ctx_train  = 0;
        try {
            auto mparams = common_model_params_to_llama(params);
            auto cparams = common_context_params_to_llama(params);
            const uint32_t n_streams  = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
            const bool     n_ctx_auto = params.fit_params && cparams.n_ctx == 0 && n_streams > 1;
            if (n_ctx_auto) {
                cparams.n_ctx = n_ctx_fit;
            }
            // a paired draft context is created with the main context as its ctx_other, which stays loaded for it
            common_fit_loaded loaded_main;
            common_fit_loaded * keep_main = (has_draft || spec_mtp) && params.speculative.draft.ctx_paired ? &loaded_main : nullptr;
            m.mem = common_get_device_memory_data(paths, &mparams, &cparams, m.devs, n_gpu_layers, n_skip, n_ctx_train, m.n_expert, keep_main, log_level);
            if (n_ctx_auto && n_ctx_fit == 0) {
                n_ctx_fit     = (uint32_t) std::min<uint64_t>((uint64_t) n_ctx_train*n_streams, UINT32_MAX);
                cparams.n_ctx = n_ctx_fit;
                m.mem = common_get_device_memory_data(paths, &mparams, &cparams, m.devs, n_gpu_layers, n_skip, n_ctx_train, m.n_expert, keep_main, log_level);
            }
            m.dft_own.assign(m.devs.size(), 0);

            // a draft model or an MTP context uses the same devices
            if (has_draft || spec_mtp) {
                common_params params_dft = common_base_params_to_speculative(params);
                auto mparams_dft = common_model_params_to_llama(params_dft);
                auto cparams_dft = common_context_params_to_llama(params_dft);
                if (spec_mtp) {
                    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                }
                cparams_dft.n_rs_seq  = 0;
                cparams_dft.n_ctx     = cparams.n_ctx != 0 ? cparams.n_ctx : n_ctx_train;
                // the context of some draft models (e.g. DFlash) cannot be created without it
                cparams_dft.ctx_other = loaded_main.ctx.get();

                std::vector<ggml_backend_dev_t> devs_dft;
                uint32_t n_expert_dft = 0;
                const auto mem_dft = common_get_device_memory_data(params_dft.model.get_paths(), &mparams_dft, &cparams_dft, devs_dft,
                    n_gpu_layers, n_skip, n_ctx_train, n_expert_dft, nullptr, log_level);
                // it allocates its graphs in the compute buffers of the main context if the program pairs the two contexts,
                // unless the cache keeps experts in them
                const bool shared = params.speculative.draft.ctx_paired && devs_dft == m.devs &&
                    m.mem.back().compute_shareable && mem_dft.back().compute_shareable;
                for (size_t j = 0; j < devs_dft.size(); j++) {
                    for (size_t i = 0; i < m.devs.size(); i++) {
                        if (devs_dft[j] == m.devs[i]) {
                            m.mem[i].model   += has_draft ? mem_dft[j].model : 0; // an MTP context runs on the weights of the main model
                            m.mem[i].context += mem_dft[j].context;
                            if (shared) {
                                m.dft_own[i]     = (int64_t) std::min(m.mem[i].compute, mem_dft[j].compute);
                                m.mem[i].compute = std::max(m.mem[i].compute, mem_dft[j].compute);
                            } else {
                                m.mem[i].compute += mem_dft[j].compute;
                            }
                        }
                    }
                }
            }
        } catch (const std::exception & e) {
            LOG_WRN("%s: failed to measure the memory use: %s\n", __func__, e.what());
            return false;
        }
        return true;
    };

    auto margin = [&](size_t i) {
        return (int64_t) params.fit_params_target[std::min(i, params.fit_params_target.size() - 1)];
    };
    auto used = [](const common_device_memory_data & d) {
        return (int64_t) (d.model + d.context + d.compute);
    };
    // the host weights that a load reads into the RAM: tensors that are read on demand stay in the mapped file
    auto host_weights = [](const measurement & m) {
        return (int64_t) m.mem.back().model - (int64_t) m.mem.back().model_lazy;
    };
    // the part of the cache that device i gets, as llama_moe_cache splits its size: by --tensor-split if it is given,
    // else by the memory that the device has free when the cache is created, after the model and the context
    auto weight = [&](const measurement & m, size_t i) {
        if (std::any_of(params.tensor_split, params.tensor_split + m.devs.size(), [](float x) { return x != 0.0f; })) {
            return (double) std::max(params.tensor_split[i], 0.0f);
        }
        return (double) std::max<int64_t>(m.mem[i].free - (int64_t) (m.mem[i].model + m.mem[i].context), 1);
    };
    // what device i has left after the margin, and 64 MiB less so that --fit still sees the margin when the free memory moves a little
    // the free memory of an integrated GPU is the RAM, which the host weights need too
    // dft_own: a draft context does not share the compute buffers of the main context
    auto room_dev = [&](const measurement & m, size_t i, bool dft_own = false) {
        const auto & host = m.mem.back();
        const int64_t shared = ggml_backend_dev_type(m.devs[i]) == GGML_BACKEND_DEVICE_TYPE_IGPU ? host_weights(m) + (int64_t) (host.context + host.compute) : 0;
        return m.mem[i].free - used(m.mem[i]) - margin(i) - 64*MiB - shared - (dft_own ? m.dft_own[i] : 0);
    };
    // the largest cache that leaves this on every device, an estimate: a size is checked with the cache in place, see fits
    auto room = [&](const measurement & m, bool dft_own = false) {
        double sum = 0.0;
        for (size_t i = 0; i < m.devs.size(); i++) {
            sum += weight(m, i);
        }
        int64_t res = INT64_MAX;
        for (size_t i = 0; i < m.devs.size(); i++) {
            const int64_t r = room_dev(m, i, dft_own);
            if (r <= 0) {
                return r;
            }
            const double w = weight(m, i);
            if (w > 0.0) {
                res = std::min(res, (int64_t) std::min((double) r*sum/w, 1e18));
            }
        }
        return res == INT64_MAX ? (int64_t) 0 : res;
    };
    // whether a measurement with the cache in place leaves the margin on every device
    // it has the cache of each device as llama_moe_cache splits it, and the compute buffers of a draft context that cannot share those of the cache
    auto fits = [&](const measurement & mc) {
        for (size_t i = 0; i < mc.devs.size(); i++) {
            if (room_dev(mc, i) < 0) {
                return false;
            }
        }
        return true;
    };

    auto & tbo = params.tensor_buft_overrides;
    const bool   placement_user = !tbo.empty() && tbo[0].pattern != nullptr;
    const size_t size_user      = params.moe_cache_size;

    // the params as given, if no cache can be set up
    const int32_t         n_ubatch_user     = params.n_ubatch;
    const int32_t         n_batch_user      = params.n_batch;
    const int32_t         n_ubatch_dft_user = params.speculative.draft.n_ubatch; // 0: the draft context has the ubatch of the main context
    const llama_load_mode load_mode_user    = params.load_mode;
    const float           cpu_share_user    = params.moe_cache_cpu_share;
    const int32_t         threads_user[]    = { params.cpuparams.n_threads, params.cpuparams_batch.n_threads };
    auto restore = [&]() {
        if (!placement_user && !tbo.empty()) {
            tbo[0] = { nullptr, nullptr };
        }
        params.moe_cache_size             = size_user;
        params.n_ubatch                   = n_ubatch_user;
        params.n_batch                    = n_batch_user;
        params.speculative.draft.n_ubatch = n_ubatch_dft_user;
        params.load_mode                  = load_mode_user;
        params.moe_cache_cpu_share        = cpu_share_user;
        params.cpuparams.n_threads        = threads_user[0];
        params.cpuparams_batch.n_threads  = threads_user[1];
    };

    // without the cache first: what the model needs as it is
    measurement m;
    params.moe_cache_size = 0;
    const bool measured = measure(m);
    params.moe_cache_size = size_user;
    if (!measured) {
        return;
    }
    if (m.devs.empty() || m.n_expert == 0) {
        LOG_WRN("%s: %s, nothing is changed\n", __func__, m.devs.empty() ? "no device to offload to" : "the model has no experts");
        return;
    }
    const int64_t host_before = host_weights(m);

    std::string line_placement = "kept as given";
    if (!placement_user) {
        bool fits = true;
        int64_t free_sum = 0;
        int64_t used_sum = 0;
        for (size_t i = 0; i < m.devs.size(); i++) {
            fits      = fits && room_dev(m, i) + 64*MiB >= 0;
            free_sum += m.mem[i].free;
            used_sum += used(m.mem[i]);
        }
        if (fits && size_user == 0) {
            LOG_INF("%s: the model fits in the device memory (%" PRId64 " of %" PRId64 " MiB free), no experts are kept in the CPU and the MoE cache is not used\n",
                __func__, used_sum/MiB, free_sum/MiB);
            return;
        }

        // all the experts in the CPU, as -cmoe
        if (tbo.size() < llama_max_tensor_buft_overrides()) {
            tbo.resize(llama_max_tensor_buft_overrides(), { nullptr, nullptr });
        }
        tbo[0] = llm_ffn_exps_cpu_override();
        params.moe_cache_size = 0;
        const bool ok = measure(m);
        params.moe_cache_size = size_user;
        if (!ok || (room(m) <= 0 && size_user == 0)) {
            restore();
            LOG_WRN("%s: the model does not fit in the device memory without its experts either, nothing is changed\n", __func__);
            return;
        }
        line_placement = string_format("all, as -cmoe (the model needs %" PRId64 " MiB, the devices have %" PRId64 " MiB free)", used_sum/MiB, free_sum/MiB);
    }
    const int64_t host_model   = host_weights(m);
    const int64_t host_experts = placement_user ? host_model : host_model - host_before;

    // ubatch: a prompt uploads the experts that it uses once per ubatch, so larger is faster, and the compute buffers of the devices grow with it
    // devices that lend their compute buffers to the cache while only small ubatches run (see llama_moe_cache::borrow) lose no cache to them during generation:
    // there the largest of 8192, 4096, 2048 and 1024 is taken that costs at most half of the room of the cache, and the batch size grows with it if it is not given
    // on other devices: the batch size (at most 2048) or 1024, when it costs at most a quarter of the room of the cache
    // a draft context has compute buffers of its own when the cache keeps experts in those of the main context, which is taken as given for the larger ubatches
    // its ubatch does not grow with the one of the main context, unless it is given: it has no MoE cache, so it uploads no experts per ubatch,
    // and its larger compute buffers would take memory from the cache of the main context
    // a preset can set the ubatch and the batch size too
    static const int32_t n_ubatch_default = common_params().n_ubatch;
    static const int32_t n_batch_default  = common_params().n_batch;
    // the ubatches of up to n_lent tokens keep experts in the compute buffers, 0 if a device does not lend its buffer or with more sequences than that
    uint32_t n_lent = m.devs.empty() ? 0 : UINT32_MAX;
    for (size_t i = 0; i < m.devs.size(); i++) {
        n_lent = std::min(n_lent, m.mem[i].moe_borrow_n_tokens);
    }
    if ((uint32_t) std::max(params.n_parallel, 1) > n_lent) {
        n_lent = 0;
    }
    // the size of the experts that the cache keeps in the compute buffers during generation with the current params
    // measured with the cache in place, at the size that it has if a draft context shares the compute buffers: a smaller cache keeps at least as many layers there
    measurement m_cache; // the last measurement with the cache in place, without one if there is none
    auto measure_lent = [&](const measurement & m) {
        m_cache = m;
        if (n_lent == 0 || params.n_ubatch <= (int32_t) n_lent) {
            return (int64_t) 0;
        }
        const int64_t size = size_user > 0 ? (int64_t) size_user : std::min(room(m) - 8*MiB, host_model);
        if (size <= 0) {
            return (int64_t) 0;
        }
        params.moe_cache_size = (size_t) size;
        measurement mc;
        const bool ok = measure(mc);
        params.moe_cache_size = size_user;
        if (!ok) {
            return (int64_t) 0;
        }
        int64_t res = 0;
        for (size_t i = 0; i < mc.devs.size(); i++) {
            res += (int64_t) mc.mem[i].moe_borrow;
        }
        m_cache = mc;
        return res;
    };
    int64_t lent = -1; // not measured
    const bool    ubatch_fit = !keep.n_ubatch && params.n_ubatch == n_ubatch_default;
    const int32_t b_base     = params.n_batch;
    if (ubatch_fit) {
        const int32_t ub_base   = params.n_ubatch;
        // the draft context keeps this ubatch while the one of the main context is raised
        // m is measured with it: a draft ubatch that is not given is the one of the main context
        if ((has_draft || spec_mtp) && n_ubatch_dft_user == 0) {
            params.speculative.draft.n_ubatch = ub_base;
        }
        if (std::any_of(m.dft_own.begin(), m.dft_own.end(), [](int64_t v) { return v > 0; })) {
            lent = measure_lent(m);
        }
        const int64_t room_base = room(m, lent > 0);
        // the batch size limits the ubatch, unless it can grow with it
        const bool    b_free = n_lent > 0 && !keep.n_batch && b_base == n_batch_default;
        const int32_t ub_max = b_free ? 8192 : n_lent > 0 ? b_base : std::min(b_base, (int32_t) 2048);
        int32_t ub_prev = 0;
        for (int32_t ub : { 8192, 4096, 2048, 1024 }) {
            ub = std::min(ub, ub_max);
            if (ub == ub_prev || ub <= ub_base || params.n_ubatch != ub_base || (params.n_ctx > 0 && ub > params.n_ctx)) {
                continue;
            }
            ub_prev = ub;
            params.n_ubatch       = ub;
            params.n_batch        = std::max(b_base, ub);
            params.moe_cache_size = 0;
            measurement m_ub;
            bool ok = measure(m_ub);
            params.moe_cache_size = size_user;
            if (ok && size_user > 0) {
                // a size that is given: the ubatch has to leave the margin on every device with that cache in place
                measurement mc_ub;
                ok = measure(mc_ub) && fits(mc_ub);
            } else if (ok) {
                // the size follows the ubatch, it is checked with the cache in place below
                const int64_t room_ub = room(m_ub, n_lent > 0);
                ok = room_base - room_ub <= room_base/(n_lent > 0 ? 2 : 4);
            }
            if (ok) {
                m    = m_ub;
                lent = -1;
            } else {
                params.n_ubatch = ub_base;
                params.n_batch  = b_base;
            }
        }
        if (params.n_ubatch == ub_base) {
            // not raised: the draft ubatch stays as given
            params.speculative.draft.n_ubatch = n_ubatch_dft_user;
        }
    }
    if (lent < 0) {
        lent = measure_lent(m);
    }

    // load mode: the lookup within the graph and the fastest uploads need the host experts in pinned memory of the device (CUDA only)
    bool cuda = true;
    bool igpu = false;
    for (ggml_backend_dev_t dev : m.devs) {
        cuda = cuda && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0;
        igpu = igpu || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    const int64_t ram_avail = (int64_t) llama_get_memory_available();
    const int64_t ram_need  = host_model + (int64_t) (m.mem.back().context + m.mem.back().compute);
    std::string line_load = string_format("%s, kept as given", llama_load_mode_name(params.load_mode));
    if (!keep.load_mode) {
        if (cuda && !params.no_host && ram_avail > 0 && ram_need + 4096*MiB <= ram_avail) {
            // without direct I/O the file stays in the page cache and the next load is fast, if the RAM holds it next to the pinned copy
            params.load_mode = 2*ram_need + 4096*MiB <= ram_avail ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_DIRECT_IO;
            line_load = string_format("%s (%" PRId64 " MiB of host weights in pinned memory, %" PRId64 " MiB of RAM available)",
                llama_load_mode_name(params.load_mode), host_model/MiB, ram_avail/MiB);
        } else {
            line_load = string_format("%s (%s)", llama_load_mode_name(params.load_mode),
                !cuda ? "pinned host experts only help the CUDA backend" :
                params.no_host ? "--no-host" : "the host weights + 4096 MiB do not fit in the available RAM");
        }
    }
    const bool pinned = cuda && !params.no_host && (params.load_mode == LLAMA_LOAD_MODE_NONE ||
        params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    // CPU share: not chosen here, it stays 0. Whether the CPU helps with the misses depends on the machine (its RAM against the
    // link to the device, what the calls of the host cost) and is not measured here: scripts/moe-cache-tune.py measures it
    // the script is named while the cache holds less than half of the experts: with most of them cached a share only costs
    // the compute buffers that are lent to the cache hold experts during generation too
    const int64_t size_first = size_user > 0 ? (int64_t) size_user : std::min(room(m, lent > 0) - 8*MiB, host_model);
    const double  cached     = host_experts > 0 ? std::min((double) (size_first + lent)/(double) host_experts, 1.0) : 1.0;
    std::string line_share = string_format("%.2f, kept as given", (double) params.moe_cache_cpu_share);
    bool tune_hint = false;
    if (!keep.cpu_share) {
        // not on an integrated GPU: the device copies the misses within the RAM, faster than the CPU computes them
        // not with host experts that the RAM cannot hold: the CPU would read them from the file
        tune_hint  = !igpu && cached < 0.5 && (pinned || (ram_avail > 0 && ram_need <= ram_avail));
        line_share = string_format("%.2f (not measured on this machine)", (double) params.moe_cache_cpu_share);
    }

    // threads: the CPU share runs within the graph only if the threads leave 2 CPUs free
    // decode runs on --threads; --threads-batch only matters for ubatches of 2 to 8 tokens
    const int32_t n_cpu = (int32_t) std::thread::hardware_concurrency();
    std::string line_threads = string_format("%d, batch %d (not changed)", params.cpuparams.n_threads, params.cpuparams_batch.n_threads);
    if (params.moe_cache_cpu_share > 0.0f && pinned && m.devs.size() == 1 && n_cpu > 2) {
        const int32_t limit = n_cpu - 2;
        if (params.cpuparams.n_threads > limit && keep.threads) {
            line_threads = string_format("%d, batch %d (kept as given, fewer than 2 of %d CPUs are free for a CPU share within the graph)",
                params.cpuparams.n_threads, params.cpuparams_batch.n_threads, n_cpu);
        } else {
            bool changed = false;
            if (params.cpuparams.n_threads > limit) {
                params.cpuparams.n_threads = limit;
                changed = true;
            }
            if (!keep.threads_batch && params.cpuparams_batch.n_threads > limit) {
                params.cpuparams_batch.n_threads = limit;
                changed = true;
            }
            line_threads = string_format("%d, batch %d (%s, 2 of %d CPUs stay free for the CPU share within the graph)",
                params.cpuparams.n_threads, params.cpuparams_batch.n_threads, changed ? "lowered" : "not changed", n_cpu);
        }
    }

    // cache size: what the devices have left, checked with the cache in place
    std::string line_size = string_format("%zu, kept as given", (size_t) (size_user/MiB));
    if (size_user == 0) {
        // size_first is 8 MiB under the room: the state of the cache on the device is not part of its size
        int64_t size = size_first;
        bool    ok   = false;
        bool    used_cache = true;
        for (int i = 0; i < 4 && size > 0 && !ok; i++) {
            params.moe_cache_size = (size_t) size;
            measurement mc;
            if (!measure(mc)) {
                break;
            }
            m_cache = mc;
            // the device that is short lowers the size by its part of the cache
            double scale = 1.0;
            int64_t cache = 0;
            for (size_t id = 0; id < mc.devs.size(); id++) {
                const int64_t cache_dev = (int64_t) mc.mem[id].context - (int64_t) m.mem[id].context;
                const int64_t deficit   = -room_dev(mc, id);
                cache += cache_dev;
                if (deficit > 0) {
                    scale = std::min(scale, cache_dev > deficit ? (double) (cache_dev - deficit)/(double) cache_dev : 0.0);
                }
            }
            used_cache = cache > 0;
            ok         = used_cache && scale == 1.0;
            if (!ok) {
                size = used_cache ? (int64_t) ((double) size*scale) - MiB : 0;
            }
        }
        if (!ok) {
            restore();
            LOG_WRN("%s: %s, nothing is changed\n", __func__,
                used_cache ? "the devices have no room for a MoE cache" : "no layer keeps all of its experts in the CPU");
            return;
        }
        params.moe_cache_size = (size_t) size;
        if (m.devs.size() == 1) {
            const auto & d = m.mem[0];
            line_size = string_format("%" PRId64 " (%" PRId64 " free - %" PRId64 " model - %" PRId64 " context - %" PRId64 " compute - %" PRId64 " margin - 72, at most the %" PRId64 " MiB of host weights)",
                size/MiB, d.free/MiB, (int64_t) d.model/MiB, (int64_t) d.context/MiB, (int64_t) m_cache.mem[0].compute/MiB, margin(0)/MiB, host_model/MiB);
        } else {
            line_size = string_format("%" PRId64 " (what %zu devices have free after the model, the context, the compute buffers and the margins)", size/MiB, m.devs.size());
        }
    }

    const bool  ub_dft_kept = params.speculative.draft.n_ubatch != n_ubatch_dft_user;
    std::string line_ubatch = string_format("%d, kept as given", params.n_ubatch);
    if (ubatch_fit) {
        int64_t compute    = 0;
        int64_t experts    = 0;
        bool    dft_shared = false;
        for (size_t i = 0; i < m_cache.devs.size(); i++) {
            compute   += (int64_t) m_cache.mem[i].compute;
            experts   += (int64_t) m_cache.mem[i].moe_borrow;
            dft_shared = dft_shared || m_cache.dft_own[i] > 0;
        }
        line_ubatch = string_format("%d%s%s (%" PRId64 " MiB of compute buffers on the devices%s%s)", params.n_ubatch,
            params.n_batch != b_base ? string_format(", with --batch-size %d", params.n_batch).c_str() : "",
            ub_dft_kept ? string_format(", the draft context keeps %d", params.speculative.draft.n_ubatch).c_str() : "", compute/MiB,
            dft_shared ? ", shared with the draft context" : "",
            experts > 0 ? string_format(", the cache keeps %" PRId64 " MiB of experts in them during generation", experts/MiB).c_str() : "");
    }

    LOG_INF("%s: MoE cache arguments, %" PRId64 " MiB of %s in the CPU:\n", __func__, host_experts/MiB, placement_user ? "weights" : "experts");
    LOG_INF("%s:   experts in the CPU     : %s\n", __func__, line_placement.c_str());
    LOG_INF("%s:   --ubatch-size          : %s\n", __func__, line_ubatch.c_str());
    LOG_INF("%s:   --load-mode            : %s\n", __func__, line_load.c_str());
    LOG_INF("%s:   --moe-cache-cpu-share  : %s\n", __func__, line_share.c_str());
    LOG_INF("%s:   --threads              : %s\n", __func__, line_threads.c_str());
    LOG_INF("%s:   --moe-cache-mib        : %s\n", __func__, line_size.c_str());
    LOG_INF("%s: same as: %s--moe-cache-mib %zu --moe-cache-cpu-share %.2f -lm %s -t %d -tb %d -ub %d%s%s\n", __func__, placement_user ? "" : "-cmoe ",
        (size_t) (params.moe_cache_size/MiB), (double) params.moe_cache_cpu_share, llama_load_mode_name(params.load_mode),
        params.cpuparams.n_threads, params.cpuparams_batch.n_threads, params.n_ubatch,
        params.n_batch != n_batch_user ? string_format(" -b %d", params.n_batch).c_str() : "",
        ub_dft_kept ? string_format(" --spec-draft-n-ubatch %d", params.speculative.draft.n_ubatch).c_str() : "");
    if (tune_hint) {
        const double part = host_experts > 0 ? (double) ((int64_t) params.moe_cache_size + std::max<int64_t>(lent, 0))/(double) host_experts : 1.0;
        LOG_INF("%s: the cache holds %.0f%% of the %s in the CPU: --moe-cache-cpu-share may be faster on this machine, "
                "scripts/moe-cache-tune.py measures it (see docs/moe-cache.md)\n",
                __func__, 100.0*std::min(part, 1.0), placement_user ? "weights" : "experts");
    }
}

// The card layers of a model without experts by the pool's own terms (pool_layers_count). False: not counted (an own split, or the sizes are not known), the fit stands
static bool common_pool_layers(const common_params & params, llama_model_params mp, llama_context_params cp, pool_count & pc) {
    const std::vector<double> layer_b = common_model_dense_per_layer(params.model.path);
    const size_t unset = common_params().fit_params_target[0];
    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR || std::any_of(std::begin(params.tensor_split), std::end(params.tensor_split), [](float v) { return v != 0.0f; }) || (int) layer_b.size() < g_dense_movable_fork) { return false; }
    // the answer's context and a small pass, as the pool keeps them in front of the weights (dense_pool_start)
    cp.n_ctx    = 4096;
    cp.n_ubatch = std::min<uint32_t>(cp.n_ubatch, 512);
    std::vector<ggml_backend_dev_t> devs;
    uint32_t ngl = 0, nskip = 0, nctx = 0, nexp = 0;
    common_device_memory_data_vec dmd;
    try {
        dmd = common_get_device_memory_data(params.model.get_paths(), &mp, &cp, devs, ngl, nskip, nctx, nexp, nullptr, GGML_LOG_LEVEL_ERROR);
    } catch (const std::exception & e) {
        LOG_WRN("%s: the sizes are not known (%s): the layer fit stands\n", __func__, e.what());
        return false;
    }
    if (devs.empty() || dmd.size() < devs.size()) { return false; }
    pc.whole = true;   // beside the general target on every card: nothing has to leave, the layout is the loader's own
    for (size_t c = 0; c < devs.size(); ++c) { pc.whole = pc.whole && dmd[c].free - (int64_t) (dmd[c].model + dmd[c].context + dmd[c].compute) >= (int64_t) params.fit_params_target[std::min(c, params.fit_params_target.size() - 1)]; }
    if (pc.whole) { return true; }
    // the kernels are on the card before its free memory is read: they stay there beside the pool
    const int one = 1;
    std::vector<double> us(g_gpu_used.size(), 0.0);
    llama_gpu_probe_layer_fork(g_gpu_used.data(), (int) g_gpu_used.size(), common_model_main_type(params.model.path), g_dense_src_fork.n_embd, layer_b.back(), &one, 1, us.data());
    std::vector<double> layers(layer_b.begin(), layer_b.begin() + g_dense_movable_fork);
    double weights = 0.0, kv = 0.0;
    std::vector<double> room;
    for (size_t c = 0; c < devs.size(); ++c) {
        const size_t given = params.fit_params_target[std::min(c, params.fit_params_target.size() - 1)];
        weights += (double) dmd[c].model; kv += (double) dmd[c].context;
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(devs[c], &free, &total);
        room.push_back((double) free - (double) (given == unset ? llama_moe_cache_vram_margin_fork(devs[c]) : given) - (double) dmd[c].compute - 4.0 * 1048576.0);   // two of the pool's blocks: its rounding
    }
    const double own_out = (double) common_model_tensor_bytes(params.model.path, [](const char * name) { return strcmp(name, "output.weight") == 0; });
    const bool   tied    = own_out <= 0.0;
    layers_not_loaded(layers, tied ? (double) common_model_tensor_bytes(params.model.path, [](const char * name) { return strcmp(name, "token_embd.weight") == 0; }) : own_out, weights);
    const double out_b = std::max(0.0, weights - std::accumulate(layers.begin(), layers.end(), 0.0));
    pc = pool_layers_count(layers, out_b, kv / g_dense_movable_fork, room, tied);
    decide_fork("pool_layers", std::to_string(pc.n).c_str(), string_format("of %d layers lie on the cards for an answer, the output matrix (%.0f MiB) %s: %.0f MiB of weights in %.0f MiB of the last card's room beside a pass of %u tokens (%.0f MiB) "
                "and what stays free for the backend; the KV of %u tokens takes %.1f MiB a layer", g_dense_movable_fork, out_b / 1048576.0, pc.out ? "too" : "waits in RAM", pc.bytes / 1048576.0, room.back() / 1048576.0, cp.n_ubatch,
                (double) dmd[devs.size() - 1].compute / 1048576.0, cp.n_ctx, kv / g_dense_movable_fork / 1048576.0).c_str());
    return true;
}

void common_fit_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams) {
    if (!params.fit_params) {
        return;
    }

    COM_TRC("%s", "fitting params to device memory ...\n");
    COM_TRC("%s", "(for bugs during this step try to reproduce them with -fit off, or provide --verbose logs if the bug only occurs with -fit on)\n");

    // the draft context is created from the same base params and follows the main context, fit both together
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    common_params params_dft = common_base_params_to_speculative(params);

    auto mparams_dft = common_model_params_to_llama(params_dft);
    auto cparams_dft = common_context_params_to_llama(params_dft);
    if (spec_mtp) {
        cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }
    cparams_dft.n_rs_seq = 0;
    llama_model_ptr model_dry;   // kept for a second fit at another pass (dense_stay_refit)
    const uint32_t  n_ubatch_dft_given = cparams_dft.n_ubatch;
    if (has_draft) {
        // fork: the draft runs at its own ubatch (common_speculative_draft_ubatch), so fit measures it there: at the target's 4096 it counted
        // 6.3 GiB of draft compute it never takes and left the context at its 4096 minimum (Inkling 2 + DSpark)
        llama_model_params mp_dry = mparams_dft;
        mp_dry.no_alloc  = true;
        mp_dry.load_mode = LLAMA_LOAD_MODE_NONE;
        model_dry = llama_model_ptr(common_model_load(params_dft.model.get_paths(), mp_dry));
        if (model_dry) {
            cparams_dft.n_ubatch = common_speculative_draft_ubatch(model_dry.get(), cparams_dft.n_ubatch);
        }
    }

    const common_fit_extra_model extra = {
        /*.paths_model    =*/ params_dft.model.get_paths(),
        /*.mparams        =*/ &mparams_dft,
        /*.cparams        =*/ &cparams_dft,
        /*.shares_model   =*/ !has_draft, // an MTP context runs on the weights of the main model
        /*.shares_compute =*/ params.speculative.draft.ctx_paired,
    };

    // --moe kv-tail=1, with a -c or without: the KV memory is not reserved at load (it lives at the tail of the pool or in the arena, grown per request), so the fit must not count it
    // for the whole trained context: it pushed the experts of a 16 GB machine to the CPU (Qwen3.6-35B on 2 x 8 GB: 57 against 150 t/s). A small context here, the real one is set per request.
    const char * kt_fit = llama_moe_get_opt("kv-tail");
    const bool kv_grows = kt_fit && atoi(kt_fit) != 0 && kvz_grows(cparams.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED, cparams.n_seq_max, cparams.kv_unified, cparams.type_k == cparams.type_v, cparams.offload_kqv);
    const uint32_t n_ctx_before_fit = cparams.n_ctx;
    const bool ts_before_fit = std::any_of(std::begin(params.tensor_split), std::end(params.tensor_split), [](float v) { return v != 0.0f; });
    // what a second fit starts from (dense_stay_refit): the fit refuses params it has set itself
    const llama_model_params   mparams_before_fit = mparams;
    const llama_context_params cparams_before_fit = cparams;
    const std::vector<float>   split_before_fit(std::begin(params.tensor_split), std::end(params.tensor_split));
    const auto                 tbo_before_fit = params.tensor_buft_overrides;
    if (kv_grows) { cparams.n_ctx = std::max<uint32_t>(params.fit_params_min_ctx, 4096); }
    // layers that come and go: the fit counts the layers an answer can hold, so beside a small pass's graph; a prompt's larger graph takes the room of layers that leave
    const uint32_t n_ubatch_before_fit = cparams.n_ubatch;
    if (g_dense_movable_fork > 0) { cparams.n_ubatch = std::min<uint32_t>(cparams.n_ubatch, 512); }
    // with the pool the layer fit does not run: the pool counts its layers by its own terms (common_pool_layers). Without room in RAM for the layers that leave, with
    // layers or a split given by hand, or without a pool, the fit places them
    pool_count pc;
    const bool counted = g_dense_stay_fork && mparams.n_gpu_layers < 0 && dense_can_move(g_dense_layers_given_fork, g_dense_movable_fork, common_model_file_size(params.model.path), common_ram_available()) &&
                         common_pool_layers(params, mparams_before_fit, cparams_before_fit, pc);
    if (counted && !pc.whole) {
        mparams.n_gpu_layers = pc.n + 1;
        if (pc.per.size() > 1) {
            for (size_t c = 0; c < pc.per.size(); ++c) { params.tensor_split[c] = (float) (pc.per[c] + (c + 1 == pc.per.size() ? 1 : 0)); }
        }
        if (!pc.out) {
            auto & tbo = params.tensor_buft_overrides;
            const auto end = std::find_if(tbo.begin(), tbo.end(), [](const auto & o) { return o.pattern == nullptr; });
            GGML_ASSERT(tbo.end() - end >= 2);
            *end = { "^output\\.weight$", ggml_backend_cpu_buffer_type() };
            mparams.tensor_buft_overrides = tbo.data();
        }
    }
    if (!counted) { common_fit_params(params.model.get_paths(), &mparams, &cparams,
        params.tensor_split,
        params.tensor_buft_overrides.data(),
        params.fit_params_target.data(),
        params.fit_params_min_ctx,
        fit_counts_draft(has_draft || spec_mtp, g_dense_movable_fork) ? &extra : nullptr,
        params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR); }
    if (kv_grows) { cparams.n_ctx = n_ctx_before_fit; }
    cparams.n_ubatch = n_ubatch_before_fit;
    auto fit_from_start = [&](uint32_t n_ubatch, const std::vector<size_t> & target, const common_fit_extra_model * beside) {
        mparams = mparams_before_fit;
        cparams = cparams_before_fit;
        std::copy(split_before_fit.begin(), split_before_fit.end(), std::begin(params.tensor_split));
        std::copy(tbo_before_fit.begin(), tbo_before_fit.end(), params.tensor_buft_overrides.begin());
        cparams.n_ubatch = n_ubatch;
        if (kv_grows) { cparams.n_ctx = std::max<uint32_t>(params.fit_params_min_ctx, 4096); }
        std::vector<size_t> t = target;   // the fit takes a pointer it may write
        common_fit_params(params.model.get_paths(), &mparams, &cparams, params.tensor_split, params.tensor_buft_overrides.data(), t.data(), params.fit_params_min_ctx, beside,
            params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR);
        if (kv_grows) { cparams.n_ctx = n_ctx_before_fit; }
    };
    // no --moe dense-layers given: a model that is not whole on the cards keeps this fit, and the weights of its card layers are entries of the cache (dense_entries_auto).
    // One that is whole does so when its longest context needs the layers' room. Not beside the answer on the matrices' parts, which has the weights on the cards for good
    int        n_card  = dense_card_layers(g_dense_movable_fork, mparams.n_gpu_layers);
    const bool was_whole = counted ? pc.whole : n_card > g_dense_movable_fork;
    const bool halves  = llama_moe_get_opt("split-by-pass") && atoi(llama_moe_get_opt("split-by-pass")) != 0, kv_short = g_dense_kv_short_fork && !halves;
    bool       whole_moves = false;
    if (g_dense_stay_fork && g_dense_movable_fork > 0) {
        // the layers the CPU computes lie in RAM too, nothing is loaded yet: the whole model must fit there. Only the card layers' part was asked for: Gemma 4 31B with
        // 14 GiB free "needed" 3.5 GiB and took 19 (6 GB card, 16 GB of RAM)
        const size_t copy_b = common_model_file_size(params.model.path), ram_b = common_ram_available();
        if (dense_entries_auto(g_dense_layers_given_fork, g_dense_movable_fork, mparams.n_gpu_layers, copy_b, ram_b, kv_short || (!was_whole && n_card > g_dense_movable_fork))) {
            llama_moe_set_opt("dense-layers", "entries");
            g_dense_stay_fork = false;
            whole_moves = n_card > g_dense_movable_fork;
            decide_fork("dense_layers", "entries", string_format("%s (%d of %d layers and the output beside a pass of 512 tokens): the weights of its card layers "
                        "leave for %s and come back for the answer; %.1f GiB of RAM for the whole model, %.1f GiB free (--moe dense-layers=stay: fixed layers)",
                        was_whole ? "the model is whole on the cards, the KV of its longest context does not fit beside it in q4_0" : whole_moves ? "the model is whole on the cards only for an answer" : "the model is not whole on the cards",
                        n_card - 1, g_dense_movable_fork, was_whole ? "a KV that needs their room" : "a prompt's larger pass", copy_b / 1073741824.0, ram_b / 1073741824.0).c_str());
            const int way = whole_moves ? (int) DENSE_CPU : common_dense_ram_way(params, cparams.n_threads, g_dense_movable_fork, n_card - 1, ts_before_fit);
            if (way != DENSE_CPU) {   // every layer is a card's, its KV lies there, and the pool holds the weights of as many as fit; the others wait in pinned RAM
                whole_moves = true;
                n_card = mparams.n_gpu_layers = g_dense_movable_fork + 1;
                if (!llama_moe_get_opt("pipeline")) { llama_moe_set_opt("pipeline", "0"); }   // passes that overlap would each need places for the weights on their way
                if (way == DENSE_CUT) { llama_moe_set_opt("split-by-pass", "1"); }
                if (way == DENSE_SENT) { for (offload_min_fork_t f : offload_min_procs()) { f(1); } }
            }
            llama_moe_set_opt("dense-ram", dense_way_name(way));
        } else if (const char * no = dense_entries_refused(g_dense_layers_given_fork, g_dense_movable_fork, mparams.n_gpu_layers, copy_b, ram_b, kv_short)) {
            LOG_WRN("%s: moved layers are OFF, long prompts run slower: %s (%.1f GiB and a tenth needed, %.1f GiB free)\n", __func__, no, copy_b / 1073741824.0, ram_b / 1073741824.0);
        }
    }
    if (dense_stay_refit(g_dense_stay_fork, g_dense_movable_fork, mparams.n_gpu_layers)) {
        const int n_first = mparams.n_gpu_layers;
        uint32_t n_ubatch = cparams_before_fit.n_ubatch;
        if (!params.ubatch_user) { params.n_ubatch = n_ubatch = std::min<uint32_t>(n_ubatch, g_dense_ubatch_fixed_fork); }
        if (model_dry) { cparams_dft.n_ubatch = common_speculative_draft_ubatch(model_dry.get(), std::min<uint32_t>(n_ubatch_dft_given, n_ubatch)); }
        fit_from_start(n_ubatch, params.fit_params_target, fit_counts_draft(has_draft || spec_mtp, 0) ? &extra : nullptr);
        LOG_WRN("dense-pool: the model is not whole on the cards (%d of %d layers and the output beside a pass of 512 tokens): its layers stay where the fit puts them, fitted "
                "at a pass of %u tokens%s: %d on the cards\n", n_first, g_dense_movable_fork, cparams.n_ubatch, has_draft || spec_mtp ? " with the draft counted" : "", mparams.n_gpu_layers);
    }
    // layers that come and go in the pool (llama-moecache-fork.cpp, dense_layers_set): the layers the fit gave the card stay card layers, their weights are loaded to pinned RAM
    if (const std::string pat = g_dense_stay_fork ? std::string() : dense_movable_pattern(g_dense_movable_fork, mparams.n_gpu_layers, whole_moves); !pat.empty()) {
        ggml_backend_buffer_type_t host = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count() && !host; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) { host = ggml_backend_dev_host_buffer_type(d); }
        }
        auto & tbo = params.tensor_buft_overrides;
        const auto end = std::find_if(tbo.begin(), tbo.end(), [](const auto & o) { return o.pattern == nullptr; });
        const size_t copy_b = common_model_file_size(params.model.path) / g_dense_movable_fork * (n_card - 1), ram_b = common_ram_available();
        if (ram_b > 0 && ram_b < copy_b + copy_b / 10) {
            LOG_WRN("dense-pool: %.1f GiB of RAM free, the card's layers need a copy of %.1f GiB there: no layer comes and goes\n", ram_b / 1073741824.0, copy_b / 1073741824.0);
            host = nullptr;
        }
        if (host && tbo.end() - end >= 2) {   // room for this one and the list's end
            static std::string keep;   // the override keeps a pointer to its pattern
            keep = pat;
            *end = { keep.c_str(), host };
            mparams.tensor_buft_overrides = tbo.data();
            LOG_WRN("dense-pool: the weights of the card's %d layers are loaded to pinned RAM, they come and go in the pool\n", n_card - 1);
        }
    }
    g_fit_made_ts_fork = !ts_before_fit && std::any_of(std::begin(params.tensor_split), std::end(params.tensor_split), [](float v) { return v != 0.0f; });
}

// fork: the tensor split above is fit's own (not the user's -ts): a draft model must not take it, fit measured the draft at its own layout
bool common_fit_made_ts_fork() { return g_fit_made_ts_fork; }

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#endif

// --refresh-ssd: every file of the model is rewritten in place with its own bytes
// before anything reads it. Data written long ago reads slower on many SSDs (charge drift, read retries): the two-card machine's NVMe read GLM 3.0 (written two months before, 706 extents, so not
// fragmentation) at 5.0-5.4 GB/s and a fresh file at 6.9-7.3 GB/s. The same bytes go back to the same offsets, so the content never changes and a run cut short leaves every
// block old or new, both the same data; the mtime is put back. O_DIRECT both ways (no page cache copy of 100+ GB); the bytes past the last 4 KiB boundary stay as they are.
static void common_refresh_ssd(const common_params & params) {
    const char * on = llama_moe_get_opt("refresh-ssd");
    if (!on || atoi(on) == 0 || params.model.path.empty()) { return; }
#if defined(__linux__)
    std::vector<std::string> files;
    const std::string & p0 = params.model.path;
    int no = 0, cnt = 0;
    char prefix[PATH_MAX];
    if (p0.size() > 20 && sscanf(p0.c_str() + p0.size() - 20, "-%5d-of-%5d.gguf", &no, &cnt) == 2 && cnt > 1 && no >= 1 &&
        llama_split_prefix(prefix, sizeof prefix, p0.c_str(), no - 1, cnt) > 0) {   // a split model: every part
        for (int i = 0; i < cnt; ++i) {
            char sp[PATH_MAX];
            if (llama_split_path(sp, sizeof sp, prefix, i, cnt) > 0) { files.push_back(sp); }
        }
    } else {
        files.push_back(p0);
    }
    const size_t CH = 64ull << 20;
    void * buf = nullptr;
    if (posix_memalign(&buf, 4096, CH) != 0) { LOG_WRN("%s: --refresh-ssd: no 64 MiB buffer, nothing rewritten\n", __func__); return; }
    for (const std::string & f : files) {
        const int fd = open(f.c_str(), O_RDWR | O_DIRECT);
        if (fd < 0) { LOG_WRN("%s: --refresh-ssd: %s not opened for O_DIRECT writing (%s), left as it is\n", __func__, f.c_str(), strerror(errno)); continue; }
        struct stat st {};
        if (fstat(fd, &st) != 0) { close(fd); continue; }
        const size_t end = (size_t) st.st_size & ~(size_t) 4095;
        LOG_WRN("%s: --refresh-ssd: %s: rewriting %.1f GB in place\n", __func__, f.c_str(), end / 1e9);
        const int64_t t0 = ggml_time_us();
        int64_t t_said = t0, t_rd = 0, t_wr = 0;
        size_t off = 0;
        const char * err = nullptr;
        while (off < end) {
            const size_t n = std::min(CH, end - off);
            const int64_t a = ggml_time_us();
            if (pread(fd, buf, n, (off_t) off) != (ssize_t) n) { err = "read"; break; }
            const int64_t b = ggml_time_us();
            if (pwrite(fd, buf, n, (off_t) off) != (ssize_t) n) { err = "write"; break; }
            const int64_t c = ggml_time_us();
            t_rd += b - a; t_wr += c - b; off += n;
            if (c - t_said > 10000000) { t_said = c; LOG_INF("%s: --refresh-ssd: %.1f of %.1f GB, %.0f s\n", __func__, off / 1e9, end / 1e9, (c - t0) / 1e6); }
        }
        fdatasync(fd);
        const struct timespec ts[2] = { st.st_atim, st.st_mtim };
        futimens(fd, ts);   // the same content: the same time
        close(fd);
        LOG_WRN("%s: --refresh-ssd: %s: %.1f of %.1f GB rewritten in %.0f s; the old data read at %.2f GB/s, written at %.2f GB/s%s%s\n", __func__, f.c_str(), off / 1e9, end / 1e9,
                (ggml_time_us() - t0) / 1e6, t_rd ? off / (t_rd / 1e6) / 1e9 : 0.0, t_wr ? off / (t_wr / 1e6) / 1e9 : 0.0, err ? "; stopped at a failed " : "", err ? err : "");
    }
    free(buf);
#else
    LOG_WRN("%s: --refresh-ssd: Linux only so far, nothing rewritten\n", __func__);
#endif
}

// a GPU takes part: one of the -dev list, else any GPU the backends found; -ngl 0 keeps every layer on the CPU (-dev none: a list of one null device)
static bool common_gpus_in_use_fork(const common_params & params) {
    if (params.n_gpu_layers == 0) { return false; }
    if (!params.devices.empty()) {
        for (auto * d : params.devices) { if (d && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) { return true; } }
        return false;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto t = ggml_backend_dev_type(ggml_backend_dev_get(i));
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) { return true; }
    }
    return false;
}

// what only a model that writes text needs before its load: drafts, the switches of its passes, output sizes, the thread search, the expert cache's fit
static void common_text_start_fork(common_params & params) {
    common_spec_auto(params);
    common_features_pick(params);
    // fork: the server sized the target's outputs from the draft cap of its own common_spec_auto call, before the placement picked the cards. This call's
    // state key names the picked cards and can find a stored depth with a deeper cap (Inkling 2 Mini + DSpark, one 3090: max 5 there, 6 here): the draft
    // then offered 6 tokens, the verify call asked 7 outputs of a target built for 6 and failed (NaN logits at token 0, HTTP 500). Raised, never lowered
    // (0 is the call's own size; TTS and pooled embeddings set theirs from the batch)
    if (params.n_outputs_max_per_seq > 0 || params.n_outputs_max > 0) {
        const auto lim = common_speculative_get_output_limits(params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
        if (params.n_outputs_max_per_seq > 0) { params.n_outputs_max_per_seq = std::max(params.n_outputs_max_per_seq, lim.per_seq); }
        if (params.n_outputs_max > 0)         { params.n_outputs_max         = std::max(params.n_outputs_max, lim.total); }
    }
    // the decode pool holds every CPU this process may run on, and the thread search (llama_context::thread_tune_feed) only lowers the count inside it. It
    // starts at the computed count (below: the true cores) or at the count an earlier server stored. Only for a count that
    // came from the default; the batch count is not changed here.
    if (params.cpuparams.auto_threads && common_autotune_on(params)) {
        params.cpuparams.n_threads = common_cpu_allowed_count_fork();   // every CPU this process may run on: a taskset or container mask cuts it (the physical-core default can exceed it)
        if (!params.threads_batch_set) { params.cpuparams_batch.n_threads = std::min<int32_t>(params.cpuparams_batch.n_threads, params.cpuparams.n_threads); }
    }
    common_moe_cache_fit(params);
}

common_init_result::common_init_result(common_params & params, bool model_only) :
    pimpl(new impl{}) {
    // fork: a draft model (DSpark/DFlash, EAGLE3, Gemma 4 assistant) given as the main model cannot run alone: it reads the target's embeddings
    // and output. Said once here; before, the fit and the placement retries reported "out of memory" three times.
    if (!params.model.path.empty()) {
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        if (gguf_context * g = gguf_init_from_file(params.model.path.c_str(), gp)) {
            const int64_t k = gguf_find_key(g, "general.architecture");
            const std::string arch = k >= 0 ? gguf_get_val_str(g, k) : "";
            gguf_free(g);
            if (common_arch_draft_only_fork(arch)) {
                LOG_ERR("%s: '%s' is a draft model (architecture %s): it runs only beside its target model. Give the target with -m and this file with -md\n",
                        __func__, params.model.path.c_str(), arch.c_str());
                return;
            }
        }
    }
    common_refresh_ssd(params);
    common_moe_cache_auto(params);
    if (!common_media_start_fork()) {
        common_text_start_fork(params);
    }

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);
    if (params.cpuparams.auto_threads && common_autotune_on(params)) {
        cparams.n_threads = common_thread_start_fork(common_cpu_physical_count_fork(), params.cpuparams.n_threads);
    }

    common_fit_apply(params, mparams, cparams);
    // fork: a GPU is there but the fit left it no layer (the device
    // is out of memory for even one): an error, not a run on the CPU. Experts the placement keeps in RAM are no such fallback. -ngl 0 runs on the CPU.
    if (params.n_gpu_layers == -1 && mparams.n_gpu_layers == 0 && common_gpus_in_use_fork(params)) {
        LOG_ERR("%s: the GPU holds no layer of this model after fitting it to device memory (out of memory on the device): not running on the CPU instead (-ngl 0 does that)\n", __func__);
        return;
    }

    const size_t swap0 = params.load_pinned_auto ? common_swap_out_bytes() : 0;
    llama_model * model = common_model_load(params.model.get_paths(), mparams);
    // real memory pressure, not the kernel moving idle pages of other programs to swap (zram)
    const size_t swapped = params.load_pinned_auto ? common_swap_out_bytes() - swap0 : 0;
    const size_t avail   = params.load_pinned_auto ? common_ram_available() : 0;
    // no silent fallback to mmap: a pinned load that swapped or left little RAM is reported and the run goes on pinned (a different load mode behind the user's back
    // gave unexplained t/s); a failed load is an error. A model that does not fit is pinned as far as it reaches and the rest is mapped, and the log says how much of each.
    if (params.load_pinned_auto && model != NULL && (swapped > (2ull << 30) || (avail && avail < (512ull << 20)))) {
        LOG_WRN("%s: pinned weights left little RAM (swapped %.1f GiB, %.1f GiB RAM left); NOT falling back to mmap, expect swapping (use -lm mmap to choose mmap)\n", __func__,
            swapped / 1073741824.0, avail / 1073741824.0);
    }
    if (model == NULL) {
        return;
    }
    if (params.load_pinned_auto) {
        LOG_INF("%s: weights pinned (swapped %.1f GiB while loading, %.1f GiB RAM left)\n", __func__,
            swapped / 1073741824.0, avail / 1073741824.0);
    } else if (params.load_pin_budget == 0 && llama_moe_get_opt("pin-budget") && atoll(llama_moe_get_opt("pin-budget")) > 0) {
        // fork: the budget came as an option (--moe pin-budget=B, run.py -nm GB) with -lm mmap: the loader pinned up to it, this line said "NOT pinned"
        // although 89.5 GiB were pinned in place (DeepSeek 4.1 + DSpark, -nm 90, rows 40162/40163 failed on that line)
        if (llama_moe_get_opt("pool-nomap")) {   // the loader took the no-mapping mode (llama-model-loader: g_pool_nomap)
            LOG_INF("%s: no mmap: up to %.1f GiB pinned (--moe pin-budget), the experts past it read from the file by the RAM pool\n", __func__,
                atoll(llama_moe_get_opt("pin-budget")) / 1073741824.0);
        } else {
            LOG_INF("%s: weights pinned as far as they reach: up to %.1f GiB pinned (--moe pin-budget, in tensor order), the rest mapped (mmap / page cache)\n", __func__,
                atoll(llama_moe_get_opt("pin-budget")) / 1073741824.0);
        }
    } else if (params.load_pin_budget > 0 && llama_moe_get_opt("pool-nomap")) {
        LOG_INF("%s: no mmap: the other weights read into host buffers (up to %.1f GiB pinned), the experts read from the file by the RAM pool (hottest first)\n", __func__,
            params.load_pin_budget / 1073741824.0);
    } else if (params.load_pin_budget > 0) {
        LOG_INF("%s: weights pinned as far as they reach: the model does not fit pinned RAM, up to %.1f GiB pinned (in tensor order), the rest mapped (mmap / page cache)\n", __func__,
            params.load_pin_budget / 1073741824.0);
    } else if (params.load_mode == LLAMA_LOAD_MODE_MMAP || params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK) {
        LOG_INF("%s: weights NOT pinned: mmap / page cache (load mode %s)\n", __func__, llama_load_mode_name(params.load_mode));
    } else {   // said "mmap / page cache" for load mode none too, where no weight byte comes from a mapping
        LOG_INF("%s: weights read by the loader into its own host buffers, no mmap (load mode %s); the loader pins them (see its 'host weights read' and 'pinned in place' lines)\n",
            __func__, llama_load_mode_name(params.load_mode));
    }

    pimpl->model.reset(model);

    if (model_only) {
        return;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // these decision models return a score for each token via the embeddings output
    // TODO: maybe improve this in the future
    const auto decision_type = common_get_decision_type(model);
    // minicpm-ocr-jev reads its class scores from the pooled output, the pooling type is the one of the GGUF
    if (decision_type == COMMON_DECISION_TYPE_LAYA || decision_type == COMMON_DECISION_TYPE_KEV || decision_type == COMMON_DECISION_TYPE_CLEF ||
        decision_type == COMMON_DECISION_TYPE_CLEF_OMNI ||
        decision_type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || decision_type == COMMON_DECISION_TYPE_VLLM_DECISION2 ||
        decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV) {
        const auto pooling_type = decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV ? LLAMA_POOLING_TYPE_UNSPECIFIED : LLAMA_POOLING_TYPE_NONE;

        params.embedding    = true;
        params.pooling_type = pooling_type;

        cparams.embeddings            = true;
        cparams.pooling_type          = pooling_type;
        cparams.n_outputs_max         = cparams.n_batch;
        cparams.n_outputs_max_per_seq = 1;

        LOG_INF("%s", "decision model reads the embeddings output, enabling embedding mode\n");
    }

    // 0 is n_batch
    if ((decision_type == COMMON_DECISION_TYPE_LFM3_D1 || decision_type == COMMON_DECISION_TYPE_LFM3_D1_OMNI) && cparams.n_outputs_max != 0) {
        cparams.n_outputs_max = std::max(cparams.n_outputs_max, (uint32_t) COMMON_DECISION_LFM3_D1_MAX_OUTPUTS);
    }

    if (llama_model_classifier_free_guidance(model)) {
        params.sampling.backend_sampling = false; // the scores of two sequences are mixed on the host: a token picked on the card comes from one of them alone
        params.kv_unified   = true;
        cparams.kv_unified  = true;
        cparams.n_seq_max  *= 2;
    }

    // embeddings need the whole batch in one ubatch, so n_batch must not be larger than n_ubatch
    // (server.cpp does this check for --embedding, but before the model is loaded)
    if (cparams.embeddings && cparams.n_batch > cparams.n_ubatch) {
        LOG_WRN("embeddings enabled: setting n_batch = n_ubatch = %u\n", cparams.n_ubatch);
        cparams.n_batch = cparams.n_ubatch;
        params.n_batch  = params.n_ubatch;
    }

    // load and optionally apply lora adapters
    for (auto & la : params.lora_adapters) {
        llama_adapter_lora_ptr lora;
        lora.reset(llama_adapter_lora_init(model, la.path.c_str()));
        if (lora == nullptr) {
            COM_ERR("failed to load lora adapter '%s'\n", la.path.c_str());
            return;
        }

        char buf[1024];
        la.ptr = lora.get();
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.task_name", buf, sizeof(buf));
        la.task_name = buf;
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.prompt_prefix", buf, sizeof(buf));
        la.prompt_prefix = buf;
        pimpl->lora.emplace_back(std::move(lora)); // copy to list of loaded adapters
    }

    // updates params.sampling
    // TODO: fix naming
    common_init_sampler_from_model(model, params.sampling);

    if (params.sampling.ignore_eos && llama_vocab_eos(vocab) == LLAMA_TOKEN_NULL) {
        COM_WRN("%s", "vocab does not have an EOS token, ignoring --ignore-eos\n");
        params.sampling.ignore_eos = false;
    }

    // initialize once
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        if (llama_vocab_is_eog(vocab, i)) {
            COM_TRC("added %s logit bias = %f\n", common_token_to_piece(vocab, i).c_str(), -INFINITY);
            params.sampling.logit_bias_eog.push_back({i, -INFINITY});
        }
    }

    if (params.sampling.ignore_eos) {
        // add EOG biases to the active set of logit biases
        params.sampling.logit_bias.insert(
                params.sampling.logit_bias.end(),
                params.sampling.logit_bias_eog.begin(), params.sampling.logit_bias_eog.end());
    }

    // init the backend samplers as part of the context creation
    pimpl->samplers.resize(cparams.n_seq_max);
    pimpl->samplers_seq_config.resize(cparams.n_seq_max);

    // fork: a failed context creation leaves the backend samplers initialised; every retry below takes fresh ones (the second init asserted, the 8 GB laptop)
    auto make_samplers = [&]() {
        for (int i = 0; i < (int) cparams.n_seq_max; ++i) {
            pimpl->samplers[i].reset(common_sampler_init(model, params.sampling));
            pimpl->samplers_seq_config[i] = { i, common_sampler_get(pimpl->samplers[i].get()) };
        }
    };
    make_samplers();

    if (params.sampling.backend_sampling) {
        cparams.samplers   = pimpl->samplers_seq_config.data();
        cparams.n_samplers = pimpl->samplers_seq_config.size();
    }

    llama_moe_set_options((params.moe_opts + (common_autotune_on(params) ? "" : (params.moe_opts.empty() ? "autotune=0" : ",autotune=0"))).c_str());
    llama_context * lctx = llama_init_from_model(model, cparams);
    // the compute buffers did not fit (a card near its limit): the largest ubatch that does, by bisection between the largest that fit and the smallest that
    // did not, in 32-token steps (halving left GLM 3.0 at 8192 for good after one refused 16384, where the size between them fits). Every
    // try below one that fit is a new context: the one that fit is freed first, its buffers would crowd the next. Only an ubatch of ours, the user's -ub is
    // respected. (A GPU fault at run time, Xid 31, kills the CUDA context and cannot be retried.)
    // Down only: the context's first reserve already cuts the micro-batch to what the card's free VRAM holds (fixed part + per token,
    // sched_reserve), so a failure here means that size did not fit either; climbing back between a fit and a failure (the bisection) built
    // 8 contexts on the 8 GB laptop's RTX 4060 for an actual range of 3616-3936 tokens, each pinning the host inputs again.
    if (lctx == NULL && (!params.ubatch_user || common_autotune_on(params)) && cparams.n_ubatch > 128) {   // a clamp by -ub may still need to go lower
        while (!lctx && cparams.n_ubatch / 2 / 32 * 32 >= 128) {
            const uint32_t bad = cparams.n_ubatch;
            cparams.n_ubatch = bad / 2 / 32 * 32;
            LOG_WRN("%s: context creation failed at ubatch %u, trying %u\n", __func__, bad, cparams.n_ubatch);
            make_samplers();
            lctx = llama_init_from_model(model, cparams);
        }
    }
#if defined(_WIN32)
    // fork: WDDM commits VRAM allocations against the system commit, and the expert cache's pool (sized from free VRAM at the first decode) comes after the
    // compute buffers. A context whose host buffers leave less commit than the free VRAM is made again at half the ubatch. the 8 GB laptop 4060 Ergo: 4608-token
    // buffers left 4.7 GiB of commit, the pool (6.0 GiB at its floor) was refused and the cache could not start.
    while (lctx && (!params.ubatch_user || common_autotune_on(params)) && cparams.n_ubatch / 2 / 32 * 32 >= 512) {
        size_t phys = 0, commit = 0, vram = 0;
        host_room_fork(&phys, &commit);
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!ggml_backend_dev_is_gpu(dev)) { continue; }
            size_t fr = 0, tot = 0;
            ggml_backend_dev_memory(dev, &fr, &tot);
            vram += fr;
        }
        if (commit == SIZE_MAX || vram == 0 || commit >= vram + ((size_t) 512 << 20)) { break; }
        const uint32_t was = cparams.n_ubatch;
        cparams.n_ubatch = was / 2 / 32 * 32;
        LOG_WRN("%s: ubatch %u leaves %.1f GiB of commit for %.1f GiB of free VRAM (the devices commit too): trying %u\n", __func__, was,
                commit / 1073741824.0, vram / 1073741824.0, cparams.n_ubatch);
        llama_free(lctx);
        make_samplers();
        lctx = llama_init_from_model(model, cparams);
    }
#endif
    // still no room: offloading host-weight ops to the GPU needs a staging buffer the size of a weight tensor on top of the compute buffers, which
    // a card near its limit does not have; without it the same graph needs less (and ran faster at low VRAM share in our tests)
    if (lctx == NULL && cparams.op_offload && !params.no_op_offload && !common_gpus_in_use_fork(params)) {   // no GPU in use (none found, -ngl 0, -dev none): as before
        cparams.op_offload = false;
        make_samplers();
        lctx = llama_init_from_model(model, cparams);
    } else if (lctx == NULL && cparams.op_offload && !params.no_op_offload) {   // fork: no silent move of the host-weight ops to the CPU
        LOG_ERR("%s: context creation failed on the GPU (out of memory): not retrying with the host-weight ops on the CPU (--no-op-offload does that)\n", __func__);
        g_opoff_oom_fork = true;   // the error above is the answer: no start-over with the fork off (it ended in "the GPU holds no layer")
    }
    if (lctx && params.cpuparams.auto_threads && common_autotune_on(params)) {
        llama_set_thread_autotune(lctx, true); // the count came from the default, not from the user: tune it on measured decode time
        if (!params.threads_batch_set) {
            // likewise the batch count, on measured prompt batches, up to the logical cores (the batch pool is created that big)
            llama_set_batch_thread_autotune(lctx, true, (int32_t) common_cpu_allowed_count_fork());
        }
    }
    if (lctx == NULL) {
        moe_auto_mark_failed();
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return;
    }

    pimpl->context.reset(lctx);

    set_process_priority(params.cpuparams.priority);

    pimpl->threadpools.init(lctx, params);
}

llama_model * common_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_init_result::context() {
    return pimpl->context.get();
}

common_sampler * common_init_result::sampler(llama_seq_id seq_id) {
    if (seq_id < 0 || seq_id >= (int) pimpl->samplers.size()) {
        return nullptr;
    }
    return pimpl->samplers[seq_id].get();
}

void common_init_result::reset_samplers() {
    for (int i = 0; i < (int) pimpl->samplers.size(); ++i) {
        llama_sampler_reset(common_sampler_get(pimpl->samplers[i].get()));
    }
}

std::vector<llama_adapter_lora_ptr> & common_init_result::lora() {
    return pimpl->lora;
}

// only for warmup and probe decodes, fill zeros as dummy input
static void common_batch_set_zero_state(common_batch & batch, const llama_model * model, std::vector<float> & zeros) {
    zeros.assign(llama_model_n_embd_nextn(model), 0.0f);
    for (int32_t i = 0; i < batch.size(); ++i) {
        batch.set_embd_state(i, { zeros.data(), 1, zeros.size() });
    }
}

void common_fork_off_apply(common_params & params) {
    if (params.fork_off) { // --fork off wins over every other fork setting, whatever the order of the options
        params.n_moe_cache_slots = 0;
        params.autotune          = false;
        params.auto_pin          = false;
        params.prefetch_experts_slots = 0;   // no staging slots (the default -1 is "auto: 3")
        params.n_moe_predict       = 0;     // no router prediction, no predictor training
        params.n_moe_predict_train = 0;
        params.sampling.backend_sampling = false;   // the server's fork default (common_params_parser_init)
    }
}

common_init_result_ptr common_init_from_params(common_params & params, bool model_only) {
#if defined(__linux__)
    // a user CPU mask (-C / -Cb): helper threads (loader, populate, probe, uploads) stay on those cores and their SMT siblings instead of the whole machine
    if (!params.fork_off && (params.cpuparams.mask_valid || params.cpuparams_batch.mask_valid) && !getenv("LLAMA_HELPER_CPUS")) {
        std::set<int> cpus;
        for (const auto * cp : { &params.cpuparams, &params.cpuparams_batch }) {
            if (!cp->mask_valid) { continue; }
            for (int c = 0; c < GGML_MAX_N_THREADS; ++c) {
                if (!cp->cpumask[c]) { continue; }
                cpus.insert(c);
                std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
                std::string l; std::getline(f, l);
                for (size_t pos = 0; pos < l.size(); ) {
                    const int a = atoi(l.c_str() + pos); int b = a;
                    const size_t d = l.find_first_of(",-", pos);
                    if (d != std::string::npos && l[d] == '-') { b = atoi(l.c_str() + d + 1); }
                    for (int i = a; i <= b; ++i) { cpus.insert(i); }
                    const size_t nx = l.find(',', pos);
                    if (nx == std::string::npos) { break; }
                    pos = nx + 1;
                }
            }
        }
        std::string list;
        for (int c : cpus) { list += (list.empty() ? "" : ",") + std::to_string(c); }
        if (!list.empty()) { setenv("LLAMA_HELPER_CPUS", list.c_str(), 1); LOG_INF("%s: helper threads stay on the user CPU mask and its SMT siblings: %s\n", __func__, list.c_str()); }
    }
#endif
    if (params.fork_off || !params.autotune) { // nothing is counted or saved
        llama_moe_set_opt("observe", "0");
    }
    common_fork_off_apply(params);
    if (params.embedding) { params.sampling.backend_sampling = false; }   // an embedding or rerank context samples nothing
    const common_params orig = params; // before the placement and tuning below change it
    common_init_result_ptr res(new common_init_result(params, model_only));

    if (g_halves_on_fork && (res->model() == NULL || (!model_only && res->context() == NULL))) {
        LOG_WRN("%s: initialisation with every matrix halved over two cards failed, starting over with whole layers per card (as --moe dense-halves=0)\n", __func__);
        res.reset();
        params = orig;
        llama_moe_set_opt("dense-halves", "0");
        res.reset(new common_init_result(params, model_only));
    }

    // last resort: the fork could not even load or create a context (out of memory) where upstream stock would run. Free everything and start over
    // with the fork off exactly as --moe cache=0 does (cache off, autotune off, the placement of upstream); not when the user forced a placement
    if ((res->model() == NULL || (!model_only && res->context() == NULL)) && !llama_moe_get_opt("mode") && !g_opoff_oom_fork &&
        orig.n_moe_cache_slots != 0 && (orig.n_moe_cache_slots != -2 || common_autotune_on(orig))) {
        moe_auto_mark_failed();
        LOG_WRN("%s: initialisation failed, starting over with the fork off (as --moe cache=0)\n", __func__);
        res.reset();                      // release the model and the memory before loading again
        params = orig;
        params.n_moe_cache_slots = 0;
        params.autotune          = false;
        res.reset(new common_init_result(params, model_only));
    }

    // the stock placement of the fitter does not fit either (MiMo 132 GB on 2 x 24 GB: it plans a 27 GiB buffer for a 24 GiB card with the default 1 GiB fit target; 4.5 GiB starts):
    // once more with a larger fit target (+20% of each GPU's memory, at least 3 GiB: 4.5 and 8 GiB start MiMo, 4 GiB does not) before giving up
    if ((res->model() == NULL || (!model_only && res->context() == NULL)) && params.fit_params && !llama_moe_get_opt("mode")) {
        common_params retry = params;
        size_t g = 0;
        for (size_t i = 0; i < ggml_backend_dev_count() && g < retry.fit_params_target.size(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (!ggml_backend_dev_is_gpu(dev)) { continue; }
            size_t mem_free = 0, mem_total = 0;
            ggml_backend_dev_memory(dev, &mem_free, &mem_total);
            retry.fit_params_target[g++] += std::max<size_t>((size_t) 3 << 30, mem_total / 100 * 20);
        }
        if (g > 0) {
            LOG_WRN("%s: the fitted placement does not fit, trying once more with a larger fit target (%zu MiB on the first GPU instead of %zu)\n", __func__,
                retry.fit_params_target[0] >> 20, params.fit_params_target[0] >> 20);
            res.reset();
            params = retry;
            res.reset(new common_init_result(params, model_only));
        }
    }

    llama_model * model = res->model();
    if (model == NULL) {
        moe_auto_mark_failed();
        COM_ERR("failed to load model '%s'\n", params.model.path.c_str());
        return res;
    }

    if (model_only) {
        return res;
    }

    llama_context * lctx = res->context();
    if (lctx == NULL) {
        moe_auto_mark_failed();
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return res;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (params.ctx_shift && !llama_memory_can_shift(llama_get_memory(lctx))) {
        COM_WRN("%s", "KV cache shifting is not supported for this context, disabling KV cache shifting\n");
        params.ctx_shift = false;
    }

    if (!params.control_vectors.empty()) {
        if (params.control_vector_layer_start <= 0) params.control_vector_layer_start = 1;
        if (params.control_vector_layer_end   <= 0) params.control_vector_layer_end   = llama_model_n_layer(model);

        const auto cvec = common_control_vector_load(params.control_vectors, llama_model_n_layer(model));
        if (cvec.n_embd == -1) {
            return res;
        }

        int err = llama_set_adapter_cvec(
                lctx,
                cvec.data.data(),
                cvec.data.size(),
                cvec.n_embd,
                params.control_vector_layer_start,
                params.control_vector_layer_end);
        if (err) {
            return res;
        }
    }

    if (llama_pooling_type(lctx) == LLAMA_POOLING_TYPE_RANK) {
        bool ok = true;

        if (llama_vocab_bos(vocab) == LLAMA_TOKEN_NULL) {
            COM_WRN("%s", "vocab does not have a  BOS token, reranking will not work\n");
            ok = false;
        }

        bool has_eos = llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL;
        bool has_sep = llama_vocab_sep(vocab) != LLAMA_TOKEN_NULL;
        bool has_rerank_prompt = llama_model_chat_template(model, "rerank") != NULL;

        if (!has_eos && !has_sep && !has_rerank_prompt) {
            COM_WRN("%s", "vocab does not have an EOS token, SEP token, or rerank prompt. Reranking will not work\n");
            ok = false;
        } else if (!has_eos) {
            COM_WRN("%s", "vocab does not have an EOS token, using SEP token as fallback\n");
        }

        if (!ok) {
            return res;
        }
    }

    if (!params.lora_init_without_apply) {
        common_set_adapter_lora(lctx, params.lora_adapters);
    }

    // --moe kv-tail=1: the KV record has no memory until the expert pool exists (it lives at the pool's tail, no allocation of its own), and the pool starts at the first
    // real decode, so there is no warm-up decode before it
    const char * kv_tail_on = llama_moe_get_opt("kv-tail");
    if (params.warmup && kv_tail_on && atoi(kv_tail_on) != 0) {
        COM_TRC("%s", "kv-tail: no warm-up run (the KV cache has no memory before the expert pool starts)\n");
    } else
    if (params.warmup) {
        COM_TRC("%s", "warming up the model with an empty run - please wait ... (--no-warmup to disable)\n");

        std::vector<llama_token> tmp;
        llama_token bos = llama_vocab_bos(vocab);
        llama_token eos = llama_vocab_eos(vocab);

        // some models (e.g. T5) don't have a BOS token
        if (bos != LLAMA_TOKEN_NULL) {
            tmp.push_back(bos);
        }
        if (eos != LLAMA_TOKEN_NULL) {
            tmp.push_back(eos);
        }
        if (tmp.empty()) {
            tmp.push_back(0);
        }

        if (llama_model_has_encoder(model)) {
            common_batch batch = common_batch_get_one(lctx, tmp);
            llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get());
            llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
            if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
                decoder_start_token_id = bos;
            }
            tmp.clear();
            tmp.push_back(decoder_start_token_id);
        }
        if (llama_model_has_decoder(model)) {
            llama_moe_cache_defer_fork(lctx, true); // start the cache on the first real decode
            tmp.resize(std::min(tmp.size(), (size_t) params.n_batch));
            common_batch batch = common_batch_get_one(lctx, tmp);
            std::vector<float> zeros;
            common_batch_set_zero_state(batch, model, zeros);
            llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            llama_synchronize(lctx);
            llama_memory_clear(llama_get_memory(lctx), true);
            llama_moe_cache_defer_fork(lctx, false);
        }
        llama_memory_clear(llama_get_memory(lctx), true);
        llama_synchronize(lctx);
        llama_perf_context_reset(lctx);

        // reset samplers to reset RNG state after warmup to the seeded state
        res->reset_samplers();
    }

    return res;
}

// the backbone of a model that speaks: it reads rows and gives states, its table may have no row for a token and it has no words to answer with
bool common_reads_rows_fork(const llama_model * model);
bool common_reads_rows_fork(const llama_model * model) {
    char arch[64] = {}, rows[8] = {};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    return llama_model_meta_val_str(model, (std::string(arch) + ".states_only").c_str(), rows, sizeof(rows)) > 0 && strcmp(rows, "true") == 0;
}
// fork: the decode graphs of the sizes the first request will meet, built before the server reports ready. Request 1 on a fresh server ran 14 graph shapes it
// had not seen (1, 3, 4, 5, 6 tokens: fuser analysis, scratch plan, stream plan each) and its decode ramped 24 -> 108 o/s while request 2 ran at 133 from the first token
// (Inkling 2 Mini + dspark: 1394 vs 1608 i/s prompt, 79 vs 113 o/s decode, same hot map, 100% expert hit). The generic warm-up above does not run with kv-tail (the KV record has
// no memory before the expert pool starts), so the first real decode is the warm-up here: n_max tokens of sizes 1..n_max, one call each, then the KV is cleared. --moe warmup-graphs=0: off.
void common_warmup_decode_fork(llama_context * lctx, int n_max, int n_widest) {
    const char * o = llama_moe_get_opt("warmup-graphs");
    if (o && atoi(o) == 0) { return; }
    const llama_model * model = llama_get_model(lctx);
    if (!llama_model_has_decoder(model) || llama_model_has_encoder(model)) { return; }
    if (common_reads_rows_fork(model)) { return; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_token tok = llama_vocab_bos(vocab);
    if (tok == LLAMA_TOKEN_NULL) { tok = 0; }
    const int64_t t0 = ggml_time_us();
    int done = 0;
    const std::vector<int> rounds = spec_warm_rounds_fork(n_max, std::min(n_widest, (int) std::min(llama_n_batch(lctx), llama_n_ctx_seq(lctx))));
    for (int n : rounds) {
        std::vector<llama_token> tmp((size_t) n, tok);
        common_batch batch = common_batch_get_one(lctx, tmp);
        std::vector<float> zeros;
        common_batch_set_zero_state(batch, model, zeros);
        if (n == n_widest) { for (auto & t : batch.tokens) { t.output = true; } }   // a copy's round reads the logits of every row; the context has room for exactly this one
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) { break; }
        llama_synchronize(lctx);
        llama_memory_clear(llama_get_memory(lctx), true);
        ++done;
    }
    llama_memory_clear(llama_get_memory(lctx), true);
    llama_synchronize(lctx);
    llama_perf_context_reset(lctx);
    LOG_INF("%s: warmed the decode graphs of 1..%d and %d tokens (%d calls) in %.2f s before the server is ready\n", __func__, std::max(1, n_max), rounds.back(), done, (ggml_time_us() - t0) / 1e6);
    std::vector<double> us;
    uint32_t tokens = 0;
    const auto run = [&](int n) {
        const uint32_t n_vocab = (uint32_t) std::max(1, llama_vocab_n_tokens(vocab));
        std::vector<llama_token> tmp;
        for (int i = 0; i < n; ++i) { tmp.push_back((llama_token) (++tokens * 7919u % n_vocab)); }   // tokens that differ: experts change with them as in an answer
        common_batch batch = common_batch_get_one(lctx, tmp);
        std::vector<float> zeros;
        common_batch_set_zero_state(batch, model, zeros);
        const int64_t t = ggml_time_us();
        const bool ok = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        llama_synchronize(lctx);
        return ok ? (double) (ggml_time_us() - t) : -1.0;
    };
    // what a token of an answer takes on the matrices' parts and on whole layers: with it each request calculates whether its answer pays for the change of place. Each place runs for
    // --moe split-time-ms, long enough for a power limit to act as it does in an answer
    const auto split_time = [&](bool parts) {
        LLAMA_API bool llama_split_time_fork(llama_context * ctx, bool parts, double us);   // llama-context.cpp (no header edit)
        if (!llama_split_time_fork(lctx, parts, 0.0)) { return; }
        const char * e = llama_moe_get_opt("split-time-ms");
        const double most = (e ? atof(e) : 1000.0) * 1e3;
        std::vector<double> v;
        std::string seen;
        double at = 0.0, sum = 0.0, mark = 100e3;
        int n = 0;
        run(1);   // builds the graph
        for (double t; at < most && v.size() + 3 < llama_n_ctx_seq(lctx) && (t = run(1)) > 0.0; ) {
            v.push_back(t);
            at  += t;
            sum += t;
            ++n;
            if (at >= mark) { seen += string_format(", to %.1f s %.2f", at / 1e6, sum / n / 1e3); sum = 0.0; n = 0; mark *= 2.0; }
        }
        COM_INF("an answer's token on %s: %.2f ms (%zu tokens; ms a token%s)\n", parts ? "the matrices' parts" : "whole layers", settled_token_us(v) / 1e3, v.size(), seen.c_str());
        llama_split_time_fork(lctx, parts, settled_token_us(v));
        llama_memory_clear(llama_get_memory(lctx), true);
    };
    {   // the pad of the answer's reads (llama-kvpad-fork.h), decided here and kept: single tokens behind a pass of another size, so the first builds its graph again
        LLAMA_API int llama_kv_pad_start_fork(const llama_context * ctx, const double * us, int n);   // llama-context.cpp (no header edit)
        int want = llama_kv_pad_start_fork(lctx, nullptr, 0);
        for (bool ok = want > 0 && run(2) > 0.0; ok && want > (int) us.size(); want = llama_kv_pad_start_fork(lctx, us.data(), (int) us.size())) {
            while (ok && (int) us.size() < want) { const double t = run(1); ok = t > 0.0; if (ok) { us.push_back(t); } }
        }
        llama_memory_clear(llama_get_memory(lctx), true);
    }
    split_time(true);
    if (g_dense_claim_us_fork > 0.0) {   // the claim against the clock: a way whose estimator is off is seen here, on this PC
        run(1);   // builds the graph
        std::vector<double> v;
        for (double t; v.size() < 8 && (t = run(1)) > 0.0; ) { v.push_back(t); }
        if (!v.empty()) {
            std::sort(v.begin(), v.end());
            const double got = v[v.size() / 2];
            LOG_WRN("dense_ram: %s claimed %.1f ms a token, the start measured %.1f ms (%+.0f %%)\n", llama_moe_get_opt("dense-ram"), g_dense_claim_us_fork / 1e3, got / 1e3, 100.0 * (got / g_dense_claim_us_fork - 1.0));
        }
        llama_memory_clear(llama_get_memory(lctx), true);
        g_dense_claim_us_fork = 0.0;
    }
    {   // the pipeline over several cards: one pass of the real graph timed at a few lengths, each twice (the first builds its graph), for the calculated pass sizes
        LLAMA_API int  llama_pipe_probe_begin_fork(const llama_context * ctx, int * lens, int cap);   // llama-context.cpp (no header edit)
        LLAMA_API void llama_pipe_probe_end_fork(const int * lens, const double * us, int n);
        int    lens[8];
        double us[8] = { 0.0 };
        const int64_t t1 = ggml_time_us();
        const int k = llama_pipe_probe_begin_fork(lctx, lens, 8);
        const uint32_t n_vocab = (uint32_t) std::max(1, llama_vocab_n_tokens(llama_model_get_vocab(model)));
        uint32_t rnd = 2463534242u;   // mixed tokens: one repeated token sends the whole pass to the same few experts of every layer
        bool ok = k > 0;
        for (int r = 0; ok && r < 2 * k; ++r) {
            std::vector<llama_token> tmp((size_t) lens[r / 2]);
            for (auto & t : tmp) { rnd ^= rnd << 13; rnd ^= rnd >> 17; rnd ^= rnd << 5; t = (llama_token) (rnd % n_vocab); }
            common_batch batch = common_batch_get_one(lctx, tmp);
            std::vector<float> zeros;
            common_batch_set_zero_state(batch, model, zeros);
            const int64_t t = ggml_time_us();
            ok = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            llama_synchronize(lctx);
            us[r / 2] = (double) (ggml_time_us() - t);
            llama_memory_clear(llama_get_memory(lctx), true);
        }
        if (k > 0) {
            llama_pipe_probe_end_fork(lens, us, ok ? k : 0);
            std::string at;
            for (int i = 0; i < k; ++i) { at += string_format("%s%.1f ms at %d tokens", i ? ", " : "", us[i] / 1e3, lens[i]); }
            COM_INF("pipeline: one pass of the whole graph: %s (%s, measured in %.0f ms)\n", at.c_str(),
                    ok ? "the prompt's pass sizes are calculated from it" : "failed, the probe layer's times stay", (ggml_time_us() - t1) / 1e3);
        }
    }
    split_time(false);   // the weights lie whole from here on, for the first prompt too
    {   // the cards' shares of a prompt pass in token ranges, found on a few passes of mixed tokens, so request 1 starts with them (--moe split-preheat=0: off).
        // Behind split_time: on the matrices' parts such a pass has no cut (Qwen3.8 27B stopped here). The kernels run: a dry pass has no times
        LLAMA_API int  llama_split_ratio_pass_fork(llama_context * ctx, bool first, bool failed);   // llama-context.cpp (no header edit)
        LLAMA_API void llama_moe_heat_quiet_fork(bool on);   // llama-moecache-fork.cpp: the mixed tokens' experts are not counted as used
        const uint32_t n_vocab = (uint32_t) std::max(1, llama_vocab_n_tokens(vocab));
        uint32_t rnd = 2463534242u;
        const int64_t t1 = ggml_time_us();
        int passes = 0;
        bool ok = true;
        llama_moe_heat_quiet_fork(true);
        for (int n = llama_split_ratio_pass_fork(lctx, true, false); n > 0; n = llama_split_ratio_pass_fork(lctx, false, !ok)) {
            std::vector<llama_token> tmp((size_t) n);
            for (auto & t : tmp) { rnd ^= rnd << 13; rnd ^= rnd >> 17; rnd ^= rnd << 5; t = (llama_token) (rnd % n_vocab); }
            common_batch batch = common_batch_get_one(lctx, tmp);
            std::vector<float> zeros;
            common_batch_set_zero_state(batch, model, zeros);
            ok = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            llama_synchronize(lctx);
            llama_memory_clear(llama_get_memory(lctx), true);
            ++passes;
        }
        llama_moe_heat_quiet_fork(false);
        if (passes > 0) { COM_INF("card ratio: %d passes in %.0f ms\n", passes, (ggml_time_us() - t1) / 1e3); }
    }
}

// fork: the decode thread count, measured before the server is ready (such decisions are made at the start, on measured data, and none
// inside a request). The context walks its counts on the tokens decoded here (llama_context::thread_tune_feed, src/llama-threadstart-fork.h): single tokens of
// a pseudo-random stream, so the experts change from token to token and their weights come from RAM as in decode. --moe thr-at-start=0: off.
LLAMA_API bool llama_thread_start_begin_fork(llama_context * ctx, int cores, double read1, double bw);
LLAMA_API int  llama_thread_start_left_fork(void);
LLAMA_API void llama_thread_start_end_fork(void);
void common_threads_at_start_fork(llama_context * lctx) {
    const llama_model * model = llama_get_model(lctx);
    if (!llama_model_has_decoder(model) || llama_model_has_encoder(model)) { return; }
    const auto & topo = common_cpu_topo_get_fork();
    const double read1 = !topo.bw.empty() && topo.bw[0].first == 1 ? topo.bw[0].second : 0.0;
    if (!llama_thread_start_begin_fork(lctx, common_cpu_physical_count_fork(), read1, topo.plateau_gbs)) { return; }
    const uint32_t n_vocab = (uint32_t) std::max(1, llama_vocab_n_tokens(llama_model_get_vocab(model)));
    const int64_t t0 = ggml_time_us();
    uint32_t r = 2463534242u;
    int n = 0;
    while (llama_thread_start_left_fork() > 0) {
        if (llama_memory_seq_pos_max(llama_get_memory(lctx), 0) + 2 >= (llama_pos) llama_n_ctx(lctx)) { llama_memory_clear(llama_get_memory(lctx), true); }   // a small context: from position 0 again
        r ^= r << 13; r ^= r >> 17; r ^= r << 5;
        std::vector<llama_token> tmp(1, (llama_token) (r % n_vocab));
        common_batch batch = common_batch_get_one(lctx, tmp);
        std::vector<float> zeros;
        common_batch_set_zero_state(batch, model, zeros);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) { llama_thread_start_end_fork(); break; }
        llama_synchronize(lctx);
        ++n;
    }
    llama_memory_clear(llama_get_memory(lctx), true);
    llama_synchronize(lctx);
    llama_perf_context_reset(lctx);
    LOG_INF("%s: %d warm-up tokens in %.2f s for the decode thread count, before the server is ready\n", __func__, n, (ggml_time_us() - t0) / 1e6);
}

common_init_result::~common_init_result() {
    // ini-fix: nothing of the run is recorded for the placement (static rule), and no stale-state guard erases what the cache learned (strikes):
    // the state file is never deleted from the engine
    if (true || g_moe_auto_mode.empty() || !pimpl || !pimpl->context) {
        return;
    }
    const llama_perf_context_data pd = llama_perf_context(pimpl->context.get());
    // the generation time decides what is recorded; the prompt time is only taken from real prompts (128+ tokens, below), so a short chat prompt
    // (GLM 3.5-bit short game prompt: 6 prompt tokens) still records its run: before, every stock start of such a request was thrown away and measured again
    if (pd.n_eval < 32) {
        LOG_INF("%s: MoE placement: too few tokens this run to record %s (%d prompt, %d generated)\n", __func__,
            g_moe_auto_mode.c_str(), pd.n_p_eval, pd.n_eval);
        return;
    }
    moe_auto_rec st, ca;
    std::string decided;
    moe_auto_read(g_moe_auto_file, st, ca, decided);
    moe_auto_rec & r = g_moe_auto_mode == "stock" ? st : ca;
    // the fastest per-token times seen: a cold run (model not in the page cache yet) never outweighs a warm one
    const double g_ms = pd.t_eval_ms / pd.n_eval;
    // stale state guard: what the cache learned (hot experts, tuner values) can go stale (another workload, state left by another build). A cache run
    // whose generation is more than 15% slower than the best this placement ever did, twice in a row, erases the model's learned state, so the next
    // starts relearn it. The stock record is kept; a single slow run (thermal, other load, a longer context) only counts a strike.
    if (g_moe_auto_mode == "cache" && r.have && r.n >= 2 && pd.n_eval >= 64) {
        std::string sec, pre; moe_auto_split(g_moe_auto_file, sec, pre);
        char b[16] = {0};
        int strikes = llama_state_get(sec.c_str(), (pre + ".strikes").c_str(), b, sizeof b) ? atoi(b) : 0;
        strikes = g_ms > 1.15 * r.g_ms ? strikes + 1 : 0;
        if (strikes >= 2) {
            LOG_INF("%s: MoE state looked stale (generation %.2f ms per token, best %.2f, twice in a row): erasing what was learned for this model, it relearns from the next start\n",
                __func__, g_ms, r.g_ms);
            llama_state_erase(sec.c_str(), "");
            moe_auto_write(g_moe_auto_file, st, moe_auto_rec(), "");
            llama_state_suppress_writes(true);   // marked for deletion: the engine's save when the context is freed (hot experts, tuner values, threads) writes nothing
            return;
        }
        llama_state_set(sec.c_str(), (pre + ".strikes").c_str(), std::to_string(strikes).c_str());
    }
    if (r.gr.empty() && r.have) { r.gr = { r.g_ms, r.g_max }; if (r.g_max == r.g_ms) { r.gr.pop_back(); } }   // a record from before the sample lists: its best and worst seed them
    if (r.pr.empty() && r.have && r.p_ms >= 0) { r.pr = { r.p_ms, r.p_max }; if (r.p_max == r.p_ms) { r.pr.pop_back(); } }
    if (pd.n_p_eval >= 128) { r.pr.push_back(pd.t_p_eval_ms / pd.n_p_eval); }   // a real prompt: per-token prompt cost (a few tokens would only time the fixed setup)
    r.gr.push_back(g_ms);
    if (r.pr.size() > 9) { r.pr.erase(r.pr.begin(), r.pr.end() - 9); }
    if (r.gr.size() > 9) { r.gr.erase(r.gr.begin(), r.gr.end() - 9); }
    r.have = true;
    moe_auto_refresh(r);
    r.n++;
    if (st.have && ca.have) {
        moe_auto_store_picks(g_moe_auto_file, st, ca);
        decided = moe_auto_choose(st, ca, moe_auto_p_known(st, ca) ? g_moe_auto_np : 0.0, g_moe_auto_ng, decided);
        LOG_INF("%s: MoE placement decided: %s (stock %.2f/%.2f, cache %.2f/%.2f ms per prompt/generated token)\n", __func__,
            decided.c_str(), st.p_ms, st.g_ms, ca.p_ms, ca.g_ms);
    }
    moe_auto_write(g_moe_auto_file, st, ca, decided);
}

std::string common_get_model_endpoint() {
    std::string endpoint = common_get_env("MODEL_ENDPOINT");
    if (endpoint.empty()) {
        // the HF_ENDPOINT variable is respected for backward compatibility
        endpoint = common_get_env("HF_ENDPOINT");
    }
    if (endpoint.empty()) {
        return "https://huggingface.co/";
    }
    if (endpoint.back() != '/') {
        endpoint += '/';
    }
    return endpoint;
}

char * common_get_model_or_exit(int argc, char * argv[]) {
    if (argc > 1) {
        return argv[1];
    }

    char * path = getenv("LLAMACPP_TEST_MODELFILE");
    if (!path || strlen(path) == 0) {
        fprintf(stderr, "\033[33mWARNING: No model file provided. Skipping this test. Set LLAMACPP_TEST_MODELFILE=<gguf_model_path> to silence this warning and run this test.\n\033[0m");
        exit(EXIT_SUCCESS);
    }

    return path;
}

common_context_seq_rm_type common_context_can_seq_rm(llama_context * ctx) {
    auto * mem = llama_get_memory(ctx);
    if (mem == nullptr) {
        return COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    }

    // fork: a context with rollback slots runs the probe decode too and stays RS: the expert pool and the KV records at its tail start at the first decode,
    // which belongs at load. DeepSeek 4.1 with a DSpark draft (rollback slots) skipped it: the pool start fell into the first request's prompt time, and that
    // request's sequence removal cleared KV records that had no memory yet ('tensor not allocated')
    const bool rs = llama_n_rs_seq(ctx) > 0;
    if (rs) {
        COM_TRC("%s", "the context supports bounded partial sequence removal\n");
    }

    common_context_seq_rm_type res = rs ? COMMON_CONTEXT_SEQ_RM_TYPE_RS : COMMON_CONTEXT_SEQ_RM_TYPE_PART;

    llama_memory_clear(mem, true);

    // eval 2 tokens to check if the context is compatible
    std::vector<llama_token> tmp;
    tmp.push_back(0);
    tmp.push_back(0);

    int ret;
    // fork: a decoder that reads an encoder's output needs one encode before its first call. The warm-up made it, and it does not run with kv-tail:
    // cohere-transcribe aborted at load ("llama_encode must be called first")
    // Not a draft whose encoder reads layers of its target (DFlash, DSpark, Eagle3): it takes no tokens, and the server crashed at load (GLM-5.4)
    if (llama_model_has_encoder(llama_get_model(ctx)) && llama_model_has_decoder(llama_get_model(ctx)) && llama_model_target_layer_ids_n(llama_get_model(ctx)) == 0) {
        common_batch batch = common_batch_get_one(ctx, tmp);
        llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get());
    }
    {
        common_batch batch = common_batch_get_one(ctx, tmp);
        std::vector<float> zeros;
        common_batch_set_zero_state(batch, llama_get_model(ctx), zeros);
        ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    }
    if (ret != 0) {
        COM_ERR("llama_process() failed: %d\n", ret);
        if (!rs) {
            res = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
        }
        goto done;
    }

    // try to remove the last tokens
    if (!rs && !llama_memory_seq_rm(mem, 0, 1, -1)) {
        COM_TRC("%s", "the context does not support partial sequence removal\n");
        res = COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        goto done;
    }

done:
    llama_memory_clear(mem, true);
    llama_synchronize(ctx);

    return res;
}

// fork: the preheat: dry calls of the shapes the run uses before request 1
// (the GPU records each graph without running it, the CPU computes nothing, so request 1 finds the state of a run without the preheat; real
// calls left qni4 12k 37% slower on every later request), so their kernels load now and the expert pool's tail area for CUDA shrinks to what CUDA then holds (room_area_shrink) instead
// of the startup probe's "every kernel of the build" (the 8 GB laptop Qwen3.8: 961 MiB kept, 38 used). The sizes come from the expert cache (none without its tail area).
LLAMA_API int32_t llama_moe_preheat_sizes_fork(uint32_t n_ubatch, int32_t * out, int32_t cap);   // llama-moecache-fork.cpp (no header edit)
LLAMA_API void llama_moe_preheat_quiet_fork(bool on);   // llama-moecache-fork.cpp: the calls' token-0 routing is not counted as heat
void common_context_preheat_fork(llama_context * ctx) {
    int32_t sizes[16];
    const int32_t k = llama_moe_preheat_sizes_fork(llama_n_ubatch(ctx), sizes, 16);
    if (k <= 0) {
        return;
    }
    llama_moe_preheat_quiet_fork(true);
    auto * mem = llama_get_memory(ctx);
    const int64_t t0 = ggml_time_us();
    int32_t done = 0;
    for (; done < k; ++done) {
        llama_memory_clear(mem, true);
        std::vector<llama_token> tmp((size_t) sizes[done], 0);
        common_batch batch = common_batch_get_one(ctx, tmp);
        std::vector<float> zeros;
        common_batch_set_zero_state(batch, llama_get_model(ctx), zeros);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_WRN("%s: preheat call of %d tokens failed; the rest is skipped\n", __func__, sizes[done]);
            break;
        }
    }
    llama_memory_clear(mem, true);
    llama_synchronize(ctx);
    llama_moe_preheat_quiet_fork(false);
    LOG_INF("%s: preheat: %d calls (largest %d tokens) in %.1f s\n", __func__, done, sizes[0], (ggml_time_us() - t0) / 1e6);
}

static void common_context_seq_rm(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(mem, seq_id, p0, p1)) {
        GGML_ABORT("%s", string_format("failed to remove sequence %d with p0=%d, p1=%d\n", seq_id, p0, p1).c_str());
    }
}

static void common_context_seq_cp(llama_context * ctx, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_cp(mem, seq_id_src, seq_id_dst, p0, p1);
}

static void common_context_seq_add(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_add(mem, seq_id, p0, p1, delta);
}

void common_memory::init(llama_context * ctx_tgt, llama_context * ctx_dft) {
    this->ctx_tgt = ctx_tgt;
    this->ctx_dft = ctx_dft;
}

void common_memory::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    common_context_seq_rm(ctx_tgt, seq_id, p0, p1);
    if (ctx_dft) {
        common_context_seq_rm(ctx_dft, seq_id, p0, p1);
    }
}

void common_memory::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) const {
    common_context_seq_cp(ctx_tgt, seq_id_src, seq_id_dst, p0, p1);
    if (ctx_dft) {
        common_context_seq_cp(ctx_dft, seq_id_src, seq_id_dst, p0, p1);
    }
}

void common_memory::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) const {
    common_context_seq_add(ctx_tgt, seq_id, p0, p1, delta);
    if (ctx_dft) {
        common_context_seq_add(ctx_dft, seq_id, p0, p1, delta);
    }
}

void common_set_adapter_lora(struct llama_context * ctx, std::vector<common_adapter_lora_info> & lora) {
    std::vector<llama_adapter_lora *> loras;
    std::vector<float> scales;

    for (auto & la: lora) {
        loras.push_back(la.ptr);
        scales.push_back(la.scale);
    }

    llama_set_adapters_lora(ctx, loras.data(), loras.size(), scales.data());
}

struct llama_model_params common_model_params_to_llama(common_params & params) {
    auto mparams = llama_model_default_params();

    if (!params.devices.empty()) {
        mparams.devices = params.devices.data();
    }

    mparams.n_gpu_layers    = params.n_gpu_layers;
    mparams.main_gpu        = params.main_gpu;
    mparams.split_mode      = params.split_mode;
    mparams.load_mode       = params.load_mode;
    mparams.lazy_mode = params.lazy_mode;
    mparams.tensor_split    = params.tensor_split;
    mparams.check_tensors   = params.check_tensors;
    mparams.use_extra_bufts = !params.no_extra_bufts;
    mparams.no_host         = params.no_host;

    if (params.kv_overrides.empty()) {
        mparams.kv_overrides = NULL;
    } else {
        GGML_ASSERT(params.kv_overrides.back().key[0] == 0 && "KV overrides not terminated with empty key");
        mparams.kv_overrides = params.kv_overrides.data();
    }

    if (params.tensor_buft_overrides.empty()) {
        mparams.tensor_buft_overrides = NULL;
    } else {
        GGML_ASSERT(params.tensor_buft_overrides.back().pattern == nullptr && "Tensor buffer overrides not terminated with empty pattern");
        mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
    }

    mparams.progress_callback           = params.load_progress_callback;
    mparams.progress_callback_user_data = params.load_progress_callback_user_data;
    mparams.no_alloc                    = params.no_alloc;
    mparams.load_mtp                    = params.load_mtp || std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    return mparams;
}

struct llama_model * common_model_load(const std::vector<std::string> & paths, const struct llama_model_params & mparams) {
    if (paths.size() == 1) {
        return llama_model_load_from_file(paths[0].c_str(), mparams);
    }

    std::vector<const char *> c_paths;
    c_paths.reserve(paths.size());
    for (const auto & path : paths) {
        c_paths.push_back(path.c_str());
    }
    return llama_model_load_from_splits(c_paths.data(), c_paths.size(), mparams);
}

struct llama_context_params common_context_params_to_llama(const common_params & params) {
    auto cparams = llama_context_default_params();

    cparams.n_ctx             = params.n_ctx;
    cparams.n_seq_max         = params.n_parallel;
    // fork: at least the deepest draft an active type may offer: an MTP head's cap grows to the target's bell once the target exists (spec_rs_seq_fork)
    cparams.n_rs_seq          = spec_rs_seq_fork(params.speculative.need_n_rs_seq(), common_speculative_n_max(&params.speculative));
    {   // fork: copies of the text are verified in calls longer than a model draft's: the bell gets room for them (ggml_bell_wide_tok)
        const auto & ty = params.speculative.types;
        const bool copies = std::find(ty.begin(), ty.end(), COMMON_SPECULATIVE_TYPE_NGRAM_MOD) != ty.end();
        if (copies) { llama_moe_set_opt("bell-tok", std::to_string(std::max(0, params.speculative.ngram_mod.n_max) + 1).c_str()); }
    }
    cparams.n_outputs_max     = std::max(params.n_outputs_max, 0);
    cparams.n_outputs_max_per_seq = std::max(params.n_outputs_max_per_seq, 0);
    cparams.n_batch           = params.n_batch;
    cparams.n_ubatch          = params.n_ubatch;
    cparams.n_moe_cache_slots   = params.n_moe_cache_slots == -2 ? 0 : params.n_moe_cache_slots;
    cparams.n_moe_cache_inserts = params.n_moe_cache_inserts;
    cparams.n_moe_cache_window  = params.n_moe_cache_window;
    cparams.n_moe_predict       = params.n_moe_predict;
    cparams.n_moe_predict_train = params.n_moe_predict_train;
    cparams.n_threads         = params.cpuparams.n_threads;
    cparams.n_threads_batch   = params.cpuparams_batch.n_threads == -1 ?
                                params.cpuparams.n_threads : params.cpuparams_batch.n_threads;
    cparams.embeddings        = params.embedding;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.rope_freq_base    = params.rope_freq_base;
    cparams.rope_freq_scale   = params.rope_freq_scale;
    cparams.yarn_ext_factor   = params.yarn_ext_factor;
    cparams.yarn_attn_factor  = params.yarn_attn_factor;
    cparams.yarn_beta_fast    = params.yarn_beta_fast;
    cparams.yarn_beta_slow    = params.yarn_beta_slow;
    cparams.yarn_orig_ctx     = params.yarn_orig_ctx;
    cparams.pooling_type      = params.pooling_type;
    cparams.attention_type    = params.attention_type;
    cparams.flash_attn_type   = params.flash_attn_type;
    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;
    cparams.offload_kqv       = !params.no_kv_offload;
    cparams.no_perf           = params.no_perf;
    cparams.op_offload        = !params.no_op_offload;
    cparams.prefetch_experts_slots = params.prefetch_experts_slots;
    cparams.swa_full          = params.swa_full;
    cparams.kv_unified        = params.kv_unified;

    cparams.type_k = params.cache_type_k;
    cparams.type_v = params.cache_type_v;

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    cparams.kv_offload_dir = params.kv_offload_dir.empty() ? nullptr : params.kv_offload_dir.c_str();

    return cparams;
}

//
// Threadpool utils
//

struct ggml_threadpool_params ggml_threadpool_params_from_cpu_params(const common_cpu_params & params) {
    struct ggml_threadpool_params tpp;

    ggml_threadpool_params_init(&tpp, params.n_threads); // setup the defaults

    if (params.mask_valid) {
        std::memcpy(&tpp.cpumask, &params.cpumask, GGML_MAX_N_THREADS);
    }

    tpp.prio       = params.priority;
    tpp.poll       = params.poll;
    tpp.strict_cpu = params.strict_cpu;

    return tpp;
}

common_threadpools::~common_threadpools() {
    if (!free_fn) {
        return;
    }
    free_fn(threadpool);
    free_fn(threadpool_batch);
}

void common_threadpools::init(llama_context * ctx, const common_params & params) {
    GGML_ASSERT(!threadpool);
    GGML_ASSERT(!threadpool_batch);

    COM_INF("llama threadpool init, n_threads = %d\n", (int) params.cpuparams.n_threads);

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        COM_WRN("%s", "no CPU backend found\n");
        return;
    }
    auto * reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto * ggml_threadpool_new_fn = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    free_fn = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");

    struct ggml_threadpool_params tpp_batch =
            ggml_threadpool_params_from_cpu_params(params.cpuparams_batch);
    if (params.cpuparams.auto_threads && !params.threads_batch_set) {
        // the batch tuner may use up to the logical cores: size the batch pool for it, so it differs from the decode pool
        // (graph_compute uses n_threads_batch of them, the rest idle)
        tpp_batch.n_threads = std::max(tpp_batch.n_threads, common_cpu_allowed_count_fork());
    }
    struct ggml_threadpool_params tpp =
            ggml_threadpool_params_from_cpu_params(params.cpuparams);

    // each pool needs to match the respective n_threads exactly
    // see: https://github.com/ggml-org/llama.cpp/pull/27138#issuecomment-5332307332
    if (!ggml_threadpool_params_match(&tpp, &tpp_batch)) {
        threadpool_batch = ggml_threadpool_new_fn(&tpp_batch);
        if (!threadpool_batch) {
            COM_WRN("batch threadpool create failed : n_threads %d\n", tpp_batch.n_threads);
            return;
        }

        // start the non-batch threadpool in the paused state
        tpp.paused = true;
    }

    threadpool = ggml_threadpool_new_fn(&tpp);
    if (!threadpool) {
        COM_WRN("threadpool create failed : n_threads %d\n", tpp.n_threads);
        free_fn(threadpool_batch);
        threadpool_batch = nullptr;
        return;
    }

    llama_attach_threadpool(ctx, threadpool, threadpool_batch);
}

//
// Vocab utils
//

std::vector<llama_token> common_tokenize(
  const struct llama_context * ctx,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_tokenize(vocab, text, add_special, parse_special);
}

std::vector<llama_token> common_tokenize(
    const struct llama_vocab * vocab,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    // upper limit for the number of tokens
    int n_tokens = text.length() + 2 * add_special;
    std::vector<llama_token> result(n_tokens);
    n_tokens = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
    if (n_tokens == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
    }
    if (n_tokens < 0) {
        result.resize(-n_tokens);
        int check = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
        GGML_ASSERT(check == -n_tokens);
    } else {
        result.resize(n_tokens);
    }
    return result;
}

std::string common_token_to_piece(const struct llama_context * ctx, llama_token token, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_token_to_piece(vocab, token, special);
}

std::string common_token_to_piece(const struct llama_vocab * vocab, llama_token token, bool special) {
    std::string piece;
    piece.resize(piece.capacity());  // using string internal cache, 15 bytes + '\n'
    const int n_chars = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
    if (n_chars < 0) {
        piece.resize(-n_chars);
        int check = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
        GGML_ASSERT(check == -n_chars);
    }
    else {
        piece.resize(n_chars);
    }

    return piece;
}

std::string common_detokenize(const struct llama_context * ctx, const std::vector<llama_token> & tokens, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_detokenize(vocab, tokens, special);
}

std::string common_detokenize(const struct llama_vocab * vocab, const std::vector<llama_token> & tokens, bool special) {
    std::string text;
    text.resize(std::max(text.capacity(), tokens.size()));
    int32_t n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
    if (n_chars == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Detokenization failed: output text too large, detokenization result exceeds int32_t limit");
    }
    if (n_chars < 0) {
        text.resize(-n_chars);
        n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
        GGML_ASSERT(n_chars <= (int32_t)text.size());  // whitespace trimming is performed after per-token detokenization
    }

    text.resize(n_chars);

    // NOTE: the original tokenizer decodes bytes after collecting the pieces.
    return text;
}

//
// Embedding utils
//

void common_embd_normalize(const float * inp, float * out, int n, int embd_norm) {
    double sum = 0.0;

    switch (embd_norm) {
        case -1: // no normalisation
            sum = 1.0;
            break;
        case 0: // max absolute
            for (int i = 0; i < n; i++) {
                if (sum < std::abs(inp[i])) {
                    sum = std::abs(inp[i]);
                }
            }
            sum /= 32760.0; // make an int16 range
            break;
        case 2: // euclidean
            for (int i = 0; i < n; i++) {
                sum += inp[i] * inp[i];
            }
            sum = std::sqrt(sum);
            break;
        default: // p-norm (euclidean is p-norm p=2)
            for (int i = 0; i < n; i++) {
                sum += std::pow(std::abs(inp[i]), embd_norm);
            }
            sum = std::pow(sum, 1.0 / embd_norm);
            break;
    }

    const float norm = sum > 0.0 ? 1.0 / sum : 0.0f;

    for (int i = 0; i < n; i++) {
        out[i] = inp[i] * norm;
    }
}

float common_embd_similarity_cos(const float * embd1, const float * embd2, int n){
    double sum  = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;

    for (int i = 0; i < n; i++) {
        sum  += embd1[i] * embd2[i];
        sum1 += embd1[i] * embd1[i];
        sum2 += embd2[i] * embd2[i];
    }

    // Handle the case where one or both vectors are zero vectors
    if (sum1 == 0.0 || sum2 == 0.0) {
        if (sum1 == 0.0 && sum2 == 0.0) {
            return 1.0f; // two zero vectors are similar
        }
        return 0.0f;
    }

    return sum / (sqrt(sum1) * sqrt(sum2));
}

//
// Control vector utils
//

static common_control_vector_data common_control_vector_load_one(const common_control_vector_load_info & load_info, int32_t n_layer) {
    common_control_vector_data result = { -1, {} };

    ggml_context * ctx = nullptr;
    struct gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &ctx,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(load_info.fname.c_str(), meta_gguf_params);
    if (!ctx_gguf) {
        COM_ERR("failed to load control vector file from %s\n", load_info.fname.c_str());
        return result;
    }

    int32_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    if (n_tensors == 0) {
        COM_WRN("no direction tensors found in %s\n", load_info.fname.c_str());
    }

    for (int i = 0; i < n_tensors; i++) {
        std::string name = gguf_get_tensor_name(ctx_gguf, i);

        int layer_idx = -1;

        // split on '.'
        size_t dotpos = name.find('.');
        if (dotpos != std::string::npos && name.substr(0, dotpos) == "direction") {
            try {
                layer_idx = std::stoi(name.substr(dotpos + 1));
            } catch (...) {
                layer_idx = -1;
            }
        }
        if (layer_idx < 0) {
            COM_ERR("invalid/unparsable direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx == 0) {
            COM_ERR("invalid (zero) direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx > n_layer) {
            COM_ERR("direction tensor layer index %d exceeds the model layer count %d in %s\n", layer_idx, n_layer, load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        struct ggml_tensor * tensor = ggml_get_tensor(ctx, name.c_str());
        if (tensor->type != GGML_TYPE_F32) {
            COM_ERR("invalid (non-F32) direction tensor type in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }
        if (ggml_n_dims(tensor) != 1) {
            COM_ERR("invalid (non-1D) direction tensor shape in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result.n_embd = ggml_nelements(tensor);
        } else if (ggml_nelements(tensor) != result.n_embd) {
            COM_ERR("direction tensor in %s does not match previous dimensions\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        // extend if necessary - do not store data for layer 0 (it's not used)
        result.data.resize(std::max(result.data.size(), (size_t) result.n_embd * layer_idx), 0.0f);

        const float * src = (const float *) tensor->data;
        float * dst = result.data.data() + (size_t) result.n_embd * (layer_idx - 1);  // layer 1 at [0]
        for (int j = 0; j < result.n_embd; j++) {
            dst[j] += src[j] * load_info.strength;  // allows multiple directions for same layer in same file
        }

    }

    if (result.n_embd == -1) {
        COM_WRN("skipping %s due to invalid direction tensors\n", load_info.fname.c_str());
        result.data.clear();
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx);

    return result;
}

common_control_vector_data common_control_vector_load(const std::vector<common_control_vector_load_info> & load_infos, int32_t n_layer) {
    common_control_vector_data result = { -1, {} };

    for (const auto & info : load_infos) {
        auto cur = common_control_vector_load_one(info, n_layer);

        if (cur.n_embd == -1) {
            result.n_embd = -1;
            break;
        }
        if (result.n_embd != -1 && result.n_embd != cur.n_embd) {
            COM_ERR("control vectors in %s does not match previous dimensions\n", info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result = std::move(cur);
        } else {
            result.data.resize(std::max(result.data.size(), cur.data.size()), 0.0f);  // extend if necessary
            for (size_t i = 0; i < cur.data.size(); i++) {
                result.data[i] += cur.data[i];
            }
        }
    }

    if (result.n_embd == -1) {
        COM_ERR("%s", "no valid control vector files passed\n");
        result.data.clear();
    }

    return result;
}

ggml_opt_dataset_t common_opt_dataset_init(struct llama_context * ctx, const std::vector<llama_token> & tokens, int64_t stride) {
    const int64_t ne_datapoint = llama_n_ctx(ctx);
    const int64_t ndata        = (tokens.size() - ne_datapoint - 1) / stride;
    ggml_opt_dataset_t result = ggml_opt_dataset_init(
        GGML_TYPE_I32, GGML_TYPE_I32, ne_datapoint, ne_datapoint, ndata, /*ndata_shard =*/ 1);

    llama_token * data   = (llama_token *) ggml_opt_dataset_data(result)->data;
    llama_token * labels = (llama_token *) ggml_opt_dataset_labels(result)->data;

    for (int64_t idata = 0; idata < ndata; ++idata) {
        memcpy(data   + idata*ne_datapoint, tokens.data() + idata*stride + 0, ne_datapoint*sizeof(llama_token));
        memcpy(labels + idata*ne_datapoint, tokens.data() + idata*stride + 1, ne_datapoint*sizeof(llama_token));
    }

    return result;
}

ggml_opt_optimizer_params common_opt_lr_pars(void * userdata) {
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(nullptr);
    const lr_opt &            d      = *(lr_opt *) userdata;
    result.adamw.alpha = result.sgd.alpha = d.get_lr(d.epoch);
    result.sgd.wd = result.adamw.wd = d.wd;
    return result;
}

// TODO make all command line args case-insensitive
static inline bool eq_case_insensitive(char const* a, char const* b) {
    return !
#if defined(_MSC_VER)
        _stricmp
#else
        strcasecmp
#endif // defined(_MSC_VER)
        (a, b);
}

enum ggml_opt_optimizer_type common_opt_get_optimizer(const char * n) {
    if (eq_case_insensitive("adamw", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    }
    if (eq_case_insensitive("sgd", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_SGD;
    }
    return GGML_OPT_OPTIMIZER_TYPE_COUNT;
}

// TODO simplify to use just log and exp
static float const k_log_2 = std::log(2.f);

void lr_opt::init() {
    if (lr_min > 0 && lr_min < lr0) {
        float nhalf = std::log(lr0 / lr_min) / k_log_2;
        float e     = epochs;
        if (decay_epochs > 0 && decay_epochs < e) {
            e = decay_epochs;
        } else {
            decay_epochs = e;
        }
        scale_epoch = nhalf / e;
    }
}

float lr_opt::get_lr(float epoch) const {
    float r = lr_min <= 0 ? lr0 :
        epoch >= decay_epochs ? lr_min :
        lr0 * std::pow(0.5f, epoch * scale_epoch);
    LOG_INF("epoch %.2g lr=%.2g\n", epoch, r);
    return r;
}

bool common_replay_last_token(struct llama_context * ctx, llama_token last_token, int32_t pos) {
    common_batch batch(ctx);
    batch.add(last_token, pos, 0, true);

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("%s: failed to replay last token\n", __func__);
        return false;
    }
    return true;
}

common_batch::common_batch(llama_context * ctx) : batch(llama_batch_ext_init(ctx)) {
    const auto rope_type = llama_model_rope_type(llama_get_model(ctx));
    n_pos = rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE ? GGML_MROPE_SECTIONS : 1;
}

void common_batch::clear() {
    tokens.clear();
}

int32_t common_batch::add(llama_token id, llama_pos pos, llama_seq_id seq_id, bool output) {
    tokens.push_back({ id, { pos, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { nullptr, 0, 0 }, {} });
    return size() - 1;
}

int32_t common_batch::add(llama_token id, llama_pos pos, const std::vector<llama_seq_id> & seq_ids, bool output) {
    GGML_ASSERT(!seq_ids.empty());

    const int32_t idx = add(id, pos, seq_ids[0], output);
    for (size_t s = 1; s < seq_ids.size(); ++s) {
        add_seq(idx, seq_ids[s]);
    }
    return idx;
}

bool common_batch::add_seq(int32_t idx, llama_seq_id seq_id) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].seq_ids_extra.push_back(seq_id);
    return true;
}

bool common_batch::set_output(int32_t idx, bool value) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].output = value;
    return true;
}

bool common_batch::set_embd(int32_t idx, llama_embd embd) {
    if (idx < 0 || idx >= size() || tokens[idx].embd.data != nullptr || tokens[idx].source) {
        return false;
    }
    tokens[idx].embd = embd;
    return true;
}

bool common_batch::set_embd_state(int32_t idx, llama_embd state) {
    if (idx < 0 || idx >= size() || tokens[idx].state.data != nullptr) {
        return false;
    }
    tokens[idx].state = state;
    return true;
}

bool common_batch::set_embd_state_row(int32_t idx, int32_t row) {
    if (idx < 0 || idx >= size() || row < 0 || tokens[idx].state.data != nullptr || tokens[idx].state_row >= 0) {
        return false;
    }
    tokens[idx].state_row = row;
    return true;
}

int32_t common_batch::add_embd(llama_embd embd, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, embd, { nullptr, 0, 0 }, {} };
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    return size() - 1;
}

int32_t common_batch::add_embd(const embd_source & source, int32_t row, size_t width, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    const int32_t idx = add_embd({ nullptr, 1, width }, pos, seq_id, output);
    tokens[idx].source = &source;
    tokens[idx].source_row = row;
    return idx;
}

int32_t common_batch::add_embd_row(int32_t row, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { nullptr, 0, 0 }, {} };
    t.embd_row = row;
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    return size() - 1;
}

llama_batch_ext * common_batch::get_sub_batch(int32_t off, int32_t n) {
    GGML_ASSERT(batch && "common_batch was not initialized with a context");
    GGML_ASSERT(off >= 0 && n >= 0 && off + n <= size());

    llama_batch_ext * res = batch.get();
    llama_batch_ext_clear(res);

    int32_t transferred = off;
    for (int32_t i = off; i < off + n; ++i) {
        const token & t = tokens[i];

        int32_t idx;
        if (t.id != LLAMA_TOKEN_NULL) {
            idx = llama_batch_ext_add_token(res, t.seq_id, t.id);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add token %d at index %d (error %d, n = %d)\n", __func__, t.id, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
            if (t.embd.data && !llama_batch_ext_set_embd_token(res, idx, t.embd)) {
                GGML_ABORT("%s: failed to set the embedding of token %d at index %d\n", __func__, t.id, i);
            }
        } else if (t.source) {
            idx = i - off;
            if (i >= transferred) {
                transferred = i + 1;
                while (transferred < off + n && tokens[transferred].source == t.source &&
                        tokens[transferred].seq_id == t.seq_id && tokens[transferred].source_row == t.source_row + (transferred - i)) {
                    ++transferred;
                }
                if (t.source->transfer(res, t.seq_id, t.source_row, transferred - i) != idx) {
                    throw std::runtime_error("failed to transfer embedding rows");
                }
            }
        } else if (t.embd_row >= 0) {
            idx = llama_batch_ext_add_embd_row(res, t.seq_id, t.embd_row);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add embd row %d at index %d (error %d, n = %d)\n", __func__, t.embd_row, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
        } else {
            idx = llama_batch_ext_add_embd(res, t.seq_id, t.embd);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add embedding at index %d (error %d, n = %d)\n", __func__, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
        }
        GGML_ASSERT(idx == i - off);

        for (const llama_seq_id seq_id : t.seq_ids_extra) {
            if (!llama_batch_ext_add_seq(res, idx, seq_id)) {
                GGML_ABORT("%s: failed to add seq %d to the entry at index %d\n", __func__, seq_id, i);
            }
        }
        if (t.output) {
            llama_batch_ext_set_output_logits(res, idx, true);
        }
        if (t.state.data) {
            llama_batch_ext_set_embd_state(res, idx, t.state); // contexts without a state input ignore it
        }
        if (t.state_row >= 0 && !llama_batch_ext_set_embd_state_row(res, idx, t.state_row)) {
            GGML_ABORT("%s: failed to set the state row of the entry at index %d\n", __func__, i);
        }
        if (t.span != 0 && !(llama_batch_ext_set_pool_span(res, idx, t.span) && llama_batch_ext_set_pool_span_type(res, t.span, (llama_pool_span_type) t.span_type))) {
            GGML_ABORT("%s: failed to set the span of the entry at index %d\n", __func__, i);
        }
        if (t.attn_scope != 0 && !llama_batch_ext_set_attn_scope(res, idx, t.attn_scope)) {
            GGML_ABORT("%s: failed to set the attention scope of the entry at index %d\n", __func__, i);
        }
    }

    return res;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_token * tokens, int32_t n_tokens) {
    common_batch batch(ctx);

    auto mem = llama_get_memory(ctx);
    llama_pos pos = llama_memory_seq_pos_max(mem, 0) + 1; // -1 + 1 == 0 when the memory is empty

    for (int32_t i = 0; i < n_tokens; ++i) {
        const bool output = i == n_tokens - 1;
        batch.add(tokens[i], pos, 0, output);
        pos++;
    }

    return batch;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_tokens & tokens) {
    return common_batch_get_one(ctx, tokens.data(), (int32_t) tokens.size());
}

bool common_prompt_batch_decode(
              struct llama_context * ctx,
                const llama_tokens & all_tokens,
                               int   n_new,
                               int & n_past,
                               int   n_batch,
                  std::string_view   state_path,
                              bool   save_state) {
    if (n_new == 0) {
        return true;
    }
    const int offset = all_tokens.size() - n_new;

    if (save_state && n_new > 1) {
        const int n_tokens_before_last = n_new - 1;

        GGML_ASSERT(n_new <= n_batch);

        // Decode all but the last token so we can save the memory state before decoding the last token.
        // This is done so we can restore the session state later and replay the last token.
        // Memory implementations in recurrent/hybrid models don't support removing tokens from their
        // memory, so we can't just remove the last token from the memory and replay the last token which
        // is the reason for this logic.
        llama_tokens prefix_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_tokens_before_last);
        common_batch batch_prefix = common_batch_get_one(ctx, prefix_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_prefix.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_tokens_before_last;

        llama_state_save_file(ctx, state_path.data(), all_tokens.data(), all_tokens.size());
        COM_INF("saved session before last token to %s, n_new = %zu\n", state_path.data(), all_tokens.size());

        common_batch batch_last(ctx);
        batch_last.add(all_tokens.back(), n_past, 0, true);

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_last.get())) {
            COM_ERR("%s", "failed to eval last token\n");
            return false;
        }
        n_past++;
    } else {
        llama_tokens new_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_new);
        common_batch batch = common_batch_get_one(ctx, new_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_new;
    }

    return true;
}

size_t common_prompt_checkpoint::size() const {
    return data_tgt.size() + data_dft.size() + data_spec.size();
}

bool common_prompt_checkpoint::empty() const {
    return data_tgt.empty();
}

void common_prompt_checkpoint::clear() {
    n_tokens = 0;

    pos_min = 0;
    pos_max = 0;

    data_tgt.clear();
    data_dft.clear();
    data_spec.clear();
}

void common_prompt_checkpoint::update_pos(
        int64_t n_tokens,
        llama_pos pos_min,
        llama_pos pos_max) {
    this->n_tokens = n_tokens;
    this->pos_min  = pos_min;
    this->pos_max  = pos_max;
}

extern "C" bool ggml_backend_host_ask_fork(size_t size);   // fork, ggml-backend.cpp: the RAM pool's door for host memory taken outside a buffer
extern "C" void ggml_pheap_lent_fork(bool on);

void common_prompt_checkpoint::update_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    if (ctx == nullptr) {
        return;
    }

    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    {   // fork: a checkpoint is host RAM for as long as the slot keeps it: asked of the RAM pool first, as the saved prompt states (bug-log 40)
        const bool asked = ckpt_size > data_tgt.capacity() && ggml_backend_host_ask_fork(ckpt_size);
        try { data_tgt.resize(ckpt_size); } catch (...) { if (asked) { ggml_pheap_lent_fork(false); } throw; }
        if (asked) { ggml_pheap_lent_fork(false); }
    }

    const size_t n = llama_state_seq_get_data_ext(ctx, data_tgt.data(), ckpt_size, seq_id, flags);
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
}

void common_prompt_checkpoint::update_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    if (ctx == nullptr) {
        return;
    }

    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    {   // fork: as update_tgt (bug-log 40)
        const bool asked = ckpt_size > data_dft.capacity() && ggml_backend_host_ask_fork(ckpt_size);
        try { data_dft.resize(ckpt_size); } catch (...) { if (asked) { ggml_pheap_lent_fork(false); } throw; }
        if (asked) { ggml_pheap_lent_fork(false); }
    }

    const size_t n = llama_state_seq_get_data_ext(ctx, data_dft.data(), ckpt_size, seq_id, flags);
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
}

bool common_prompt_checkpoint::load_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }

    if (data_tgt.empty()) {
        return true;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_tgt.data(), data_tgt.size(), seq_id, flags);
    return n == data_tgt.size();
}

bool common_prompt_checkpoint::load_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }

    if (data_dft.empty()) {
        return true;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_dft.data(), data_dft.size(), seq_id, flags);
    return n == data_dft.size();
}

void common_prompt_checkpoint::clear_tgt() {
    data_tgt.clear();
}

void common_prompt_checkpoint::clear_dft() {
    data_dft.clear();
    data_spec.clear();
}
