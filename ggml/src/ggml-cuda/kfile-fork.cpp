// fork: CUDA kernels from per-architecture kernel files beside the module: <module dir>/kernels/nv/<arch>/<source>.fatbin
// (kernels/amd/ for HIP).
// GPU code does not depend on the host OS (the 8 GB laptop and Linux sm89 modules hold the same SASS under the same kernel names), so the kernels
// are built once per architecture on one machine and the Linux and Windows host libraries load the same files. Every .cu file's static
// initializer registers its embedded image with the CUDA runtime: __cudaRegisterFatBinary, __cudaRegisterFunction / __cudaRegisterVar per
// kernel and variable, __cudaRegisterFatBinaryEnd. The CUDA files are compiled with those names defined to the ggml_kf_* functions here
// (CMakeLists.txt, through -Xcompiler: nvcc drops -D of names starting with __cuda), which call the runtime's own: no symbol is overridden (the 8 GB laptop's cudart.lib defines them in an object member, so a second
// definition in the module is a duplicate), and a static runtime works as well.
// Registration is held until the End call; by then the .cu file's kernel names are known, kernels/nv/kernels.idx (matched in an
// OS-neutral form: Windows mangles int64_t / size_t as x / y, Linux as l / m) names the source that holds
// them, and kernels/nv/<arch>/<source>.fatbin of the architectures of the cards present is registered in place of the embedded image (at ggml_kf_flush_fork), then the
// held calls are replayed against the real handle. No kernels/nv folder, no index entry or no file: the embedded image, as before.
// Runs inside the module's static initialization (on Windows under the loader lock): file reads only, no CUDA call.
// HIP (GGML_USE_HIP): clang emits the __hipRegister* calls itself (no End call, no header to rename them in), so this file defines them, hidden in the
// module, and calls the HIP runtime's own through its library (the one that holds hipGetDeviceCount). The files are kernels/amd/<gfx>/<source>.hsaco, code
// objects of one target each (the 8 GB laptop's ROCm 7.13 runtime runs a two-card machine-built gfx1103 code object), joined into a clang offload bundle for the cards present.

#include "ggml-impl.h"
#include "kfile-archive-fork.h"
#include "kfile-neutral-fork.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../ggml-module-dir-fork.h"   // windows.h
#ifndef _WIN32
#include <unistd.h>
#endif

#ifdef GGML_USE_HIP
#include <hip/hip_runtime_api.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#else
#include <cuda_runtime_api.h>
#endif

#if __has_include("kf-stamp.h")
#include "kf-stamp.h"   // GGML_KF_REV: the device code stamp (kf-stamp-gen.cmake, in the build tree)
#endif
#ifndef GGML_KF_REV
#define GGML_KF_REV ""
#endif

#ifndef GGML_USE_HIP
// the runtime's registration calls (crt/host_runtime.h; the pointer arguments of the launch bounds are opaque here)
extern "C" {
void ** __cudaRegisterFatBinary(void * fat_cubin);
void    __cudaRegisterFatBinaryEnd(void ** h);
void    __cudaUnregisterFatBinary(void ** h);
void    __cudaRegisterFunction(void ** h, const char * host_fun, char * device_fun, const char * device_name, int thread_limit, void * tid, void * bid,
                               void * bdim, void * gdim, int * wsize);
void    __cudaRegisterVar(void ** h, char * host_var, char * device_address, const char * device_name, int ext, size_t size, int constant, int global);
}
#define KF_REAL(f) __cuda##f
#define KF_KIND    "nv"
#define KF_EXT     ".fatbin"
#define KF_LOG     "ggml-cuda"
#else
// the HIP runtime's registration calls, from its own library: this module's definitions of the same names are the ones its .cu files call
#ifdef _WIN32
extern "C" void * __imp_hipGetDeviceCount;   // the import table's entry holds the runtime's address
#endif
namespace {
template <typename F> F kf_hip_real(const char * name) {
    static void * lib = [] {
#ifdef _WIN32
        HMODULE m = nullptr;
        GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR) __imp_hipGetDeviceCount, &m);
        return (void *) m;
#else
        Dl_info i{};
        dladdr((void *) &hipGetDeviceCount, &i);
        return i.dli_fname ? dlopen(i.dli_fname, RTLD_NOW | RTLD_NOLOAD) : nullptr;
#endif
    }();
#ifdef _WIN32
    F f = lib ? (F) GetProcAddress((HMODULE) lib, name) : nullptr;
#else
    F f = lib ? (F) dlsym(lib, name) : nullptr;
#endif
    if (!f) {
        fprintf(stderr, "ggml-hip: %s not found in the HIP runtime\n", name);
        abort();
    }
    return f;
}
}  // namespace
#define KF_HIP_FN(ret, f, params, args) \
    static ret real_##f params { static auto p = kf_hip_real<ret(*) params>("__hip" #f); return p args; }
KF_HIP_FN(void **, RegisterFatBinary, (void * w), (w))
KF_HIP_FN(void, UnregisterFatBinary, (void ** h), (h))
KF_HIP_FN(void, RegisterFunction, (void ** h, const char * hf, char * df, const char * dn, int tl, void * tid, void * bid, void * bd, void * gd, int * ws),
          (h, hf, df, dn, tl, tid, bid, bd, gd, ws))
KF_HIP_FN(void, RegisterVar, (void ** h, char * hv, char * da, const char * dn, int ext, size_t size, int c, int g), (h, hv, da, dn, ext, size, c, g))
static void real_RegisterFatBinaryEnd(void **) {}   // HIP has no End call
#define KF_REAL(f) real_##f
#define KF_KIND    "amd"
#define KF_EXT     ".hsaco"
#define KF_LOG     "ggml-hip"
#endif

namespace {

#ifdef GGML_USE_HIP
// a clang offload bundle (__CLANG_OFFLOAD_BUNDLE__, uncompressed): a host entry and one code object per target, each at a 4096-byte aligned offset
std::vector<char> offload_bundle(const std::vector<std::pair<std::string, std::vector<char>>> & objs) {
    static const std::vector<char> none;
#ifdef _WIN32
    std::vector<std::pair<std::string, const std::vector<char> *>> e = { { "host-x86_64-pc-windows-msvc-", &none } };
#else
    std::vector<std::pair<std::string, const std::vector<char> *>> e = { { "host-x86_64-unknown-linux-gnu-", &none } };
#endif
    for (const auto & o : objs) {
        e.push_back({ o.first, &o.second });
    }
    size_t pos = 32;
    for (const auto & x : e) {
        pos += 24 + x.first.size();
    }
    std::vector<uint64_t> off;
    for (const auto & x : e) {
        pos = x.second->empty() ? pos : (pos + 4095) / 4096 * 4096;
        off.push_back(pos);
        pos += x.second->size();
    }
    std::vector<char> out(pos);
    memcpy(out.data(), "__CLANG_OFFLOAD_BUNDLE__", 24);
    const uint64_t n = e.size();
    memcpy(out.data() + 24, &n, 8);
    size_t h = 32;
    for (size_t i = 0; i < e.size(); i++) {
        const uint64_t sz = e[i].second->size(), tl = e[i].first.size();
        memcpy(&out[h], &off[i], 8);
        memcpy(&out[h + 8], &sz, 8);
        memcpy(&out[h + 16], &tl, 8);
        memcpy(&out[h + 24], e[i].first.data(), tl);
        h += 24 + tl;
        if (sz) {
            memcpy(&out[off[i]], e[i].second->data(), sz);
        }
    }
    return out;
}
#endif

struct fatbin_wrapper { int magic; int version; const void * data; void * filename_or_fatbins; };

struct fn_reg  { const char * host_fun; char * device_fun; const char * device_name; int thread_limit; void * tid, * bid, * bdim, * gdim; int * wsize; };
struct var_reg { char * host_var; char * device_address; const char * device_name; int ext; size_t size; int constant, global; };

struct tu {                     // one .cu file's registration, held until its End call
    void *               wrapper = nullptr;
    void **              real    = nullptr;
    std::vector<fn_reg>  fns;
    std::vector<var_reg> vars;
    fatbin_wrapper       nw{};
    std::vector<char>    img;   // the image the runtime got: it keeps the pointer for lazy loading, so it lives as long as the process
};


struct kfiles {
    bool                                                      on = false;
    bool                                                      any = false;   // files of other device code too: asked for by name
    std::filesystem::path                                     nv;
    std::vector<std::string>                                  archs;      // the architecture folders present (sm86, sm120a, ...)
    std::unordered_map<std::string, ggml_kf_block>            packed;     // the folders in kernels.zst: a release's form, unpacked at a card's first start
    std::unordered_map<std::string, std::filesystem::path>    at;         // a folder that is not in nv: this user's own cache (nv could not be written)
    struct entry {
        std::vector<std::string>                     srcs, names;       // the sources defining it and the name in each source's file of the index's first folder
        bool                                         ambiguous = false; // two names of one form in one source: two kernels, not one
        std::unordered_map<std::string, std::string> in;                // "<folder>/<source>" -> that file's own name where it differs (built on the other OS:
                                                                        // x not l; CUB's _SM_<arch> tag)
    };
    std::unordered_map<std::string, entry> names;   // keyed by the OS-neutral form (neutral()); two different names with one form: ambiguous
    mutable int                                               absent = 0;   // kernels of the .cu files no index entry names (source_of)
    int                                                       used = 0, embedded = 0;

    kfiles() {
        const char * off = getenv("GGML_CUDA_KERNEL_FILES");   // 0: the embedded images, whatever lies beside the module
        if (off && strcmp(off, "0") == 0) {
            return;
        }
        const std::string dir = ggml_module_dir_fork();
        nv = std::filesystem::path(dir) / "kernels" / KF_KIND;
        any = off && strcmp(off, "any") == 0;
        std::error_code ec;
        if (const char * set = getenv("GGML_KERNELS_DIR"); set && *set) {   // -kernelsdir: another set of kernels, e.g. one under test, whatever device code it is of
            const std::filesystem::path other = std::filesystem::path(set) / KF_KIND;
            any |= std::filesystem::is_directory(other, ec);
            if (std::filesystem::is_directory(other, ec)) {
                nv = other;
            }
        }
        if (!std::filesystem::is_directory(nv, ec)) {
#ifdef GGML_KF_SHARED   // a kernel-file build embeds only compute_75 PTX at -O1: without its folder it ran slow and aborted later on a pool assert (the 8 GB laptop)
            if (!(off && strcmp(off, "debug") == 0)) {
                fprintf(stderr, KF_LOG ": no kernel folder %s: this build keeps its kernels in files there; copy the kernels folder of its release beside the module "
                        "(GGML_CUDA_KERNEL_FILES=0 runs the slow embedded fallback)\n", nv.string().c_str());
                abort();
            }
#endif
            if (std::filesystem::is_directory(std::filesystem::path(dir) / "kernels", ec) || (off && strcmp(off, "debug") == 0)) {
                fprintf(stderr, KF_LOG ": no kernel folder %s: the embedded images\n", nv.string().c_str());
            }
            return;
        }
        for (const auto & e : std::filesystem::directory_iterator(nv, ec)) {
            if (e.is_directory()) {
                archs.push_back(e.path().filename().string());
            }
        }
        for (const auto & [f, block] : ggml_kf_archive_folders(archive())) {
            if (f.rfind(KF_KIND "/", 0) == 0) { packed[f.substr(strlen(KF_KIND "/"))] = block; }
        }
        std::ifstream idx(nv / "kernels.idx");   // "rev <commit>": the device code the files are of; then "<source> <symbol name>" per kernel and device variable,
                                                 // and "<folder>/<source> <symbol name>" where a folder's file names it otherwise
        std::string   src, name, rev;
        while (idx >> src >> name) {
            if (src == "rev") {
                rev = name;
                continue;
            }
            const size_t slash = src.find('/');
            if (slash != std::string::npos) {
                names[neutral(name)].in[src] = name;
                continue;
            }
            entry & e = names[neutral(name)];
            const auto it = std::find(e.srcs.begin(), e.srcs.end(), src);
            if (it != e.srcs.end()) {
                e.ambiguous |= e.names[it - e.srcs.begin()] != name;
                continue;
            }
            e.srcs.push_back(src);   // a name in several sources: templates and tables each .cu file compiles for itself; sources built on
            e.names.push_back(name); // different OSes spell it differently (x, l), so each keeps its own
        }
        // files of other device code: same kernel names, other parameter layouts (wrong results, not an error), so the embedded images
        if (rev != GGML_KF_REV && any) {
            fprintf(stderr, KF_LOG ": TEST KERNELS from %s: device code %s, this build is %s\n", nv.string().c_str(), rev.empty() ? "unknown" : rev.c_str(), *GGML_KF_REV ? GGML_KF_REV : "unknown");
        } else if (rev != GGML_KF_REV) {
#ifdef GGML_KF_HOST_ONLY   // a host-only library (run.py xwin) has no embedded images to fall back to: every launch would fail with an invalid image
            fprintf(stderr, KF_LOG ": kernel files in %s are of device code %s, this build is %s and has no embedded images: install the kernels of this build "
                    "(GGML_CUDA_KERNEL_FILES=any loads them anyway)\n", nv.string().c_str(), rev.empty() ? "unknown" : rev.c_str(), *GGML_KF_REV ? GGML_KF_REV : "unknown");
            abort();
#endif
#ifdef GGML_KF_SHARED   // the embedded images are compute_75 PTX at -O1: the 8 GB laptop rc_1220 ran its prompt 3.7x slower on them, with this line the only sign
            if (!(off && strcmp(off, "debug") == 0)) {
                fprintf(stderr, KF_LOG ": kernel files in %s are of device code %s, this build is %s: install the kernels of this build "
                        "(GGML_CUDA_KERNEL_FILES=0 runs the slow embedded fallback, =any loads these files anyway)\n",
                        nv.string().c_str(), rev.empty() ? "unknown" : rev.c_str(), *GGML_KF_REV ? GGML_KF_REV : "unknown");
                abort();
            }
#endif
            fprintf(stderr, KF_LOG ": kernel files in %s are of device code %s, this build is %s: the embedded images (GGML_CUDA_KERNEL_FILES=any loads them anyway)\n",
                    nv.string().c_str(), rev.empty() ? "unknown" : rev.c_str(), *GGML_KF_REV ? GGML_KF_REV : "unknown");
            return;
        }
        on = (!archs.empty() || !packed.empty()) && !names.empty();
        if (!on) {
            fprintf(stderr, KF_LOG ": kernel folder %s unused (%zu architecture folders, %zu names in kernels.idx): the embedded images\n",
                    nv.string().c_str(), archs.size(), names.size());
        }
    }

    std::filesystem::path archive() const { return nv.parent_path() / "kernels.zst"; }

    std::filesystem::path dir(const std::string & folder) const {
        const auto it = at.find(folder);
        return it == at.end() ? nv / folder : it->second;
    }

    // the folder out of its archive, beside it, or in the user's cache where that place cannot be written; "" or what went wrong
    std::string unpack(const std::string & folder) {
        const char * c = getenv("LLAMA_CACHE");   // common/common.cpp's fs_get_cache_directory
#ifdef _WIN32
        const char * h = getenv("LOCALAPPDATA");
        const std::filesystem::path home = c ? c : h ? std::filesystem::path(h) / "llama.cpp" : std::filesystem::path();
        const unsigned long         pid  = GetCurrentProcessId();
#else
        const char * x = getenv("XDG_CACHE_HOME");
        const char * h = getenv("HOME");
        const std::filesystem::path home = c ? c : x ? std::filesystem::path(x) / "llama.cpp" : h ? std::filesystem::path(h) / ".cache" / "llama.cpp" : std::filesystem::path();
        const unsigned long         pid  = (unsigned long) getpid();
#endif
        std::string err;
        for (const std::filesystem::path & base : { nv, home.empty() ? home : home / ("kernels-" GGML_KF_REV) / KF_KIND }) {
            if (base.empty()) { break; }
            const std::filesystem::path to = base / folder, part = base / (".part-" + folder + "-" + std::to_string(pid));
            std::error_code ec;
            if (ggml_kf_folder_rev(to.string()) != GGML_KF_REV) {
                GGML_LOG_WARN(KF_LOG ": first start on this card: unpacking its kernels into %s\n", to.string().c_str());
                const auto t0 = std::chrono::steady_clock::now();
                if (!(err = ggml_kf_archive_unpack(archive(), packed[folder], KF_KIND "/" + folder, part)).empty()) {
                    fprintf(stderr, KF_LOG ": %s\n", err.c_str());
                    continue;
                }
                std::filesystem::remove_all(to, ec);   // another release's
                std::filesystem::rename(part, to, ec);
                std::filesystem::remove_all(part, ec);
                if (const std::string rev = ggml_kf_folder_rev(to.string()); rev != GGML_KF_REV) {   // not renamed (a second start that was first has put its own there: rev is right)
                    err = to.string() + (rev.empty() ? " could not be put in place" : " is of another release");
                    fprintf(stderr, KF_LOG ": %s\n", err.c_str());
                    continue;
                }
                GGML_LOG_WARN(KF_LOG ": %s ready in %.1f s\n", to.string().c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            if (base != nv) { at[folder] = to; }
            return "";
        }
        return err;
    }

    // the folder a card takes (pick: the best one of a list), out of its archive when it is not unpacked yet
    template <typename PICK>
    std::string folder_for(PICK && pick) {
        std::vector<std::string> all = archs;
        for (const auto & p : packed) { all.push_back(p.first); }
        const std::string f = pick(all);
        if (f.empty() || std::find(archs.begin(), archs.end(), f) != archs.end()) {
            return f;
        }
        if (!unpack(f).empty()) {
            return pick(archs);
        }
        archs.push_back(f);
        return f;
    }

    static std::string neutral(const std::string & n) { return ggml_kf_neutral(n); }   // kfile-neutral-fork.h

    // the index entry of a registered name; nullptr when the index does not know it or the name is ambiguous
    const entry * find(const char * name) const {
        auto it = names.find(neutral(name));
        return it == names.end() || it->second.ambiguous ? nullptr : &it->second;
    }

    // a source that defines every kernel of this .cu file; empty when the index misses one or no source holds them all
    std::string source_of(const tu & t) const {
        std::vector<const std::vector<std::string> *> srcs;
        for (const fn_reg & f : t.fns) {
            const entry * e = find(f.device_name);
            if (!e) {
                if (const char * d = getenv("GGML_CUDA_KERNEL_FILES"); d && strcmp(d, "debug") == 0) {   // the name no index entry matches (neutral form)
                    fprintf(stderr, KF_LOG ": not in kernels.idx: %s (neutral %s)\n", f.device_name, neutral(f.device_name).c_str());
                }
            }
            // a kernel no source's file has: an instance the host's architecture list asks for and the files' compile does not (mmq.cuh's JIWZ
            // order only where the list holds GB10: every MMQ file of the 8 GB laptop's host-only module had 2 such of 34 and ran the embedded compute_75
            // code, prompt 162 against 597 i/s). It stays out of the choice; launched, it fails by name (on GB10 only, for that one)
            srcs.push_back(e ? &e->srcs : nullptr);
        }
        return ggml_kf_common_source(srcs, absent);
    }

    // in one piece: every start of the program reads all files of a card's folder, some hundred MB
    static std::vector<char> whole(std::ifstream & f) {
        f.seekg(0, std::ios::end);
        const std::streamoff n = f.tellg();
        std::vector<char> b(n > 0 ? (size_t) n : 0);
        f.seekg(0);
        f.read(b.data(), (std::streamsize) b.size());
        b.resize((size_t) f.gcount());
        return b;
    }

#ifdef GGML_USE_HIP
    // every chosen target's code object of this source in one clang offload bundle (the runtime takes each card's own); empty, with the reason in why,
    // when any is missing or not an ELF code object
    std::vector<char> image(const std::string & src, std::string & why) const {
        std::vector<std::pair<std::string, std::vector<char>>> objs;
        for (const std::string & a : archs) {
            const std::filesystem::path p = dir(a) / (src + KF_EXT);
            std::ifstream f(p, std::ios::binary);
            if (!f) {
                why = p.string() + " missing";
                return {};
            }
            std::vector<char> b = whole(f);
            if (b.size() < 64 || memcmp(b.data(), "\x7f" "ELF", 4) != 0) {
                why = p.string() + " damaged (" + std::to_string(b.size()) + " bytes)";
                return {};
            }
            objs.emplace_back("hipv4-amdgcn-amd-amdhsa--" + a, std::move(b));
        }
        return offload_bundle(objs);
    }
#else
    // every chosen architecture's file of this source in one fatbin (the driver takes each card's own cubin); empty, with the reason in why, when
    // any of them is missing or damaged (a cut copy or unzip: header size plus payload size must be the file size), so no card lacks its kernels
    std::vector<char> image(const std::string & src, std::string & why) const {
        std::vector<char> payload;
        for (const std::string & a : archs) {
            const std::filesystem::path p = dir(a) / (src + ".fatbin");
            std::ifstream f(p, std::ios::binary);
            if (!f) {
                why = p.string() + " missing";
                return {};
            }
            std::vector<char> b = whole(f);
            uint32_t magic = 0;
            uint16_t hs    = 0;
            uint64_t sz    = 0;
            if (b.size() >= 16) {
                memcpy(&magic, b.data(), 4);
                memcpy(&hs, b.data() + 6, 2);
                memcpy(&sz, b.data() + 8, 8);
            }
            if (b.size() < 16 || magic != 0xBA55ED50u || hs < 16 || hs > b.size() || sz != b.size() - hs) {
                why = p.string() + " damaged (" + std::to_string(b.size()) + " bytes)";
                return {};
            }
            payload.insert(payload.end(), b.begin() + hs, b.end());
        }
        if (payload.empty()) {
            return {};
        }
        std::vector<char> out(16 + payload.size());
        const uint32_t magic = 0xBA55ED50u;
        const uint16_t ver = 1, hs = 16;
        const uint64_t sz = payload.size();
        memcpy(out.data(), &magic, 4);
        memcpy(out.data() + 4, &ver, 2);
        memcpy(out.data() + 6, &hs, 2);
        memcpy(out.data() + 8, &sz, 8);
        memcpy(out.data() + 16, payload.data(), payload.size());
        return out;
    }
#endif
};

kfiles & files() {
    static kfiles k;
    return k;
}

// the target folder of an AMD card: its gcnArchName up to the first feature (gfx90a:sramecc+:xnack- -> gfx90a), "" when absent
[[maybe_unused]] std::string pick_gfx_folder(const std::vector<std::string> & folders, const char * gcn_arch) {
    const std::string g = std::string(gcn_arch).substr(0, std::string(gcn_arch).find(':'));
    return std::find(folders.begin(), folders.end(), g) != folders.end() ? g : "";
}

std::vector<tu *> & pending() {   // .cu files registered at static initialization, waiting for ggml_kf_flush_fork
    static std::vector<tu *> p;
    return p;
}

void finish(tu * t);

// every image registered with the runtime and its kernels' names in it, for the in-process measure of what the kernels take on a card
// (ggml_backend_cuda_kernels_bytes_fork, which loads them in a context of its own): the image pointers and names live as long as the process
struct kimg { const void * image; std::vector<const char *> names; };
std::vector<kimg> & images() {
    static std::vector<kimg> v;
    return v;
}
std::unordered_map<void **, size_t> & image_of() {   // a runtime handle -> its images() entry, for the registrations without kernel files
    static std::unordered_map<void **, size_t> m;
    return m;
}

// the architecture (860, 1200) of the kernel folder each card capability is served from, filled by ggml_kf_flush_fork when the files serve every card
std::vector<std::pair<int, int>> & file_archs() {
    static std::vector<std::pair<int, int>> v;
    return v;
}

// per card: the kernel files serve it (ggml_kf_flush_fork); empty: no kernel files in use, the module's own code serves every card
std::vector<char> & served() {
    static std::vector<char> v;
    return v;
}

}  // namespace

#ifdef GGML_USE_HIP
#ifdef _WIN32
#define KF_ENTRY(cuda_name, hip_name) hip_name
#else
#define KF_ENTRY(cuda_name, hip_name) __attribute__((visibility("hidden"))) hip_name   // the module's own calls bind here, the runtime keeps its symbols
#endif
#else
#define KF_ENTRY(cuda_name, hip_name) cuda_name
#endif

extern "C" {

void ** KF_ENTRY(ggml_kf_register_fatbin, __hipRegisterFatBinary)(void * fat_cubin) {
    if (!files().on) {
        void ** h = KF_REAL(RegisterFatBinary)(fat_cubin);
        image_of()[h] = images().size();
        images().push_back({ ((fatbin_wrapper *) fat_cubin)->data, {} });
        return h;
    }
    tu * t     = new tu;
    t->wrapper = fat_cubin;
#ifdef GGML_USE_HIP
    pending().push_back(t);   // no End call in HIP: held from here until ggml_kf_flush_fork
#endif
    return (void **) t;
}

void KF_ENTRY(ggml_kf_register_function, __hipRegisterFunction)(void ** h, const char * host_fun, char * device_fun, const char * device_name, int thread_limit, void * tid, void * bid,
                               void * bdim, void * gdim, int * wsize) {
    if (!files().on) {
        KF_REAL(RegisterFunction)(h, host_fun, device_fun, device_name, thread_limit, tid, bid, bdim, gdim, wsize);
        const auto it = image_of().find(h);
        if (it != image_of().end()) { images()[it->second].names.push_back(device_name); }
        return;
    }
    ((tu *) h)->fns.push_back({ host_fun, device_fun, device_name, thread_limit, tid, bid, bdim, gdim, wsize });
}

void KF_ENTRY(ggml_kf_register_var, __hipRegisterVar)(void ** h, char * host_var, char * device_address, const char * device_name, int ext, size_t size, int constant, int global) {
    if (!files().on) {
        KF_REAL(RegisterVar)(h, host_var, device_address, device_name, ext, size, constant, global);
        return;
    }
    ((tu *) h)->vars.push_back({ host_var, device_address, device_name, ext, size, constant, global });
}

#ifndef GGML_USE_HIP
void ggml_kf_register_fatbin_end(void ** h) {
    if (!files().on) {
        KF_REAL(RegisterFatBinaryEnd)(h);
        return;
    }
    pending().push_back((tu *) h);   // registered at ggml_kf_flush_fork, when the cards are known (no CUDA call here: on Windows this runs under the loader lock)
}
#endif

#ifndef GGML_USE_HIP
// tests: every card counts as one of this compute capability (GGML_KF_SIM_CC=61: a GTX 10xx), with the sm61 folder's kernels, there as PTX the driver compiles for the real card.
// An older generation's machine code runs on no newer card
int ggml_kf_sim_cc_fork() {
    static const char * e = getenv("GGML_KF_SIM_CC");
    return e ? atoi(e) : 0;
}
#endif

// the cards' architectures pick the kernel folders (only those files are read), then every held .cu file is registered. Called by ggml_cuda_init before
// any other CUDA use; a module loaded but never initialized registers nothing
void ggml_kf_flush_fork() {
    static bool done = false;
    if (done || !files().on) {
        return;
    }
    done = true;
    kfiles & k = files();
    int      n = 0;
    std::vector<std::string> use;
    std::string              said;
    const char * mode = getenv("GGML_CUDA_KERNEL_FILES");
    // a folder of another release: same kernel names, other parameters (wrong results, not an error). A new release unzipped over an old one leaves the old one's folder
    if (!k.any) {
        for (size_t i = 0; i < k.archs.size();) {
            const std::string rev = ggml_kf_folder_rev((k.nv / k.archs[i]).string());
            if (rev == GGML_KF_REV) { ++i; continue; }
            if (!k.packed.count(k.archs[i])) {
                fprintf(stderr, KF_LOG ": %s is of another release (device code %s, this build is %s): not used\n", (k.nv / k.archs[i]).string().c_str(),
                        rev.empty() ? "unknown" : rev.c_str(), GGML_KF_REV);
            }
            k.archs.erase(k.archs.begin() + i);
        }
    }
    const char * out_env = getenv("GGML_KF_LEAVE_OUT");   // tests: this card counts as one without kernels
    const int    out     = out_env ? atoi(out_env) : -1;
#ifdef GGML_USE_HIP
    bool all = hipGetDeviceCount(&n) == hipSuccess && n > 0;   // every card has a folder: the files replace the embedded images, which then no card has
    if (all) {
        for (int d = 0; d < n; d++) {
            hipDeviceProp_t prop{};
            (void) hipGetDeviceProperties(&prop, d);
            const std::string f = d == out ? "" : k.folder_for([&](const std::vector<std::string> & v) { return pick_gfx_folder(v, prop.gcnArchName); });
            served().push_back(!f.empty());
            if (f.empty()) {
                fprintf(stderr, KF_LOG ": ROCm%d (%s, %s) has no kernels in %s: this release has none for it\n", d, prop.name, prop.gcnArchName, k.nv.string().c_str());
            }
            said += (said.empty() ? "" : ", ") + std::string("ROCm") + std::to_string(d) + " " + prop.gcnArchName + ": " + (f.empty() ? "none" : f);
            if (!f.empty() && std::find(use.begin(), use.end(), f) == use.end()) use.push_back(f);
            all &= !f.empty();
        }
    }
#else
    bool all = cudaGetDeviceCount(&n) == cudaSuccess && n > 0;   // every card has a folder: the files replace the embedded images, which then no card has
    if (all) {
        for (int d = 0; d < n; d++) {
            int maj = 0, min = 0;
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d);
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d);
            if (const int s = ggml_kf_sim_cc_fork()) { maj = s / 10; min = s % 10; }
            const std::string f = d == out ? "" : k.folder_for([&](const std::vector<std::string> & v) { return pick_arch_folder(v, maj, min); });
            served().push_back(!f.empty());
            if (f.empty()) {
                cudaDeviceProp prop{};
                (void) cudaGetDeviceProperties(&prop, d);
                fprintf(stderr, KF_LOG ": CUDA%d (%s, compute capability %d.%d) has no kernels in %s: this release has none for it\n", d, prop.name, maj, min, k.nv.string().c_str());
            }
            said += (said.empty() ? "" : ", ") + std::string("CUDA") + std::to_string(d) + " " + std::to_string(maj) + "." + std::to_string(min) + ": " + (f.empty() ? "none" : f);
            if (!f.empty() && std::find(use.begin(), use.end(), f) == use.end()) use.push_back(f);
            if (!f.empty()) file_archs().push_back({ 100 * maj + 10 * min, atoi(f.c_str() + 2) * 10 });   // "sm120a" -> 1200
            all &= !f.empty();
        }
    }
#endif
    k.archs = use;
#if defined(GGML_USE_HIP) || defined(GGML_KF_SHARED) || defined(GGML_KF_HOST_ONLY)   // the module's own code is a slow fallback or nothing
    if (!all && n > 0 && !(mode && strcmp(mode, "debug") == 0)) {   // the cards without kernels stay unused (ggml_cuda_init): one such card put every card of the PC on the
        GGML_LOG_WARN(KF_LOG ": kernels from %s (%s; %zu names indexed); a card with none is not used\n", k.nv.string().c_str(), said.c_str(), k.names.size());   // fallback
        for (tu * t : pending()) { finish(t); }
        pending().clear();
        return;
    }
#endif
    served().clear();
    if (!all) {
        file_archs().clear();
        k.archs.clear();   // finish(): the embedded image for every .cu file
        fprintf(stderr, KF_LOG ": kernel files in %s do not serve every card (%s): the embedded images\n", k.nv.string().c_str(), said.empty() ? "no device" : said.c_str());
    } else {
        GGML_LOG_WARN(KF_LOG ": kernels from %s (%s; %zu names indexed)\n", k.nv.string().c_str(), said.c_str(), k.names.size());
    }
    for (tu * t : pending()) {
        finish(t);
    }
    pending().clear();
    if (k.absent > 0) {
        GGML_LOG_WARN(KF_LOG ": %d kernels of this module are in no kernel file (instances for another architecture list): served from files otherwise, they fail if launched\n", k.absent);
    }
}

// the compiled architecture the host code tunes kernel launches for (common.cuh, GGML_KF_HOST_ARCH): the kernel folder's of a card of
// capability cc served by files, 0 for the embedded code's
// the i-th image registered with the runtime (nullptr past the last) and its kernels' names in it (ggml_backend_cuda_kernels_bytes_fork)
const void * ggml_kf_image_fork(size_t i, size_t * n_names, const char * const ** names) {
    if (i >= images().size()) {
        return nullptr;
    }
    *n_names = images()[i].names.size();
    *names   = images()[i].names.data();
    return images()[i].image;
}

// the card (the runtime's number) has kernels: ggml_cuda_init lists no other
int ggml_kf_served_fork(int card) {
    return served().empty() || (card < (int) served().size() && served()[card]);
}

int ggml_kf_file_arch_fork(int cc) {
    for (const auto & [c, a] : file_archs()) {
        if (c == cc) return a;
    }
    return 0;
}

}  // extern "C"

namespace {
void finish(tu * t) {
    void *            w   = t->wrapper;
    const std::string src = files().archs.empty() ? "" : files().source_of(*t);   // no folders: ggml_kf_flush_fork said why, once
    std::string       why = "no source in kernels.idx defines all its kernels";
    if (!src.empty()) {
        t->img = files().image(src, why);
    }
    if (!t->img.empty()) {
        t->nw      = *(fatbin_wrapper *) t->wrapper;
        t->nw.data = t->img.data();
        w          = &t->nw;
        ++files().used;
    } else if (!t->fns.empty() && !files().archs.empty()) {
        ++files().embedded;
        fprintf(stderr, KF_LOG ": no kernel file for %s (%zu kernels; %s): the embedded image\n", t->fns[0].device_name, t->fns.size(), why.c_str());
    }
    t->real = KF_REAL(RegisterFatBinary)(w);
    const bool from_file = w == &t->nw;   // the file's names (Linux mangling) replace this compiler's in every lookup by name
    auto name_in = [&](const char * n) -> const char * {   // the name in the chosen folders' files
        const auto * e = from_file ? files().find(n) : nullptr;
        if (!e) {
            return n;
        }
        // shortcut: one name per kernel, the first chosen folder's; cards of two folders whose files name a kernel differently (one folder built on
        // Windows, one on Linux) find it only on the first; build every folder of a source on one OS if such a box shows up
        const auto in = e->in.find(files().archs[0] + "/" + src);
        if (in != e->in.end()) {
            return in->second.c_str();
        }
        const auto it = std::find(e->srcs.begin(), e->srcs.end(), src);
        return it != e->srcs.end() ? e->names[it - e->srcs.begin()].c_str() : n;
    };
    images().push_back({ ((fatbin_wrapper *) w)->data, {} });
    for (const fn_reg & f : t->fns) {
        const char * n = name_in(f.device_name);
        KF_REAL(RegisterFunction)(t->real, f.host_fun, (char *) n, n, f.thread_limit, f.tid, f.bid, f.bdim, f.gdim, f.wsize);
        images().back().names.push_back(n);
    }
    for (const var_reg & v : t->vars) {
        const char * n = name_in(v.device_name);
        KF_REAL(RegisterVar)(t->real, v.host_var, (char *) n, n, v.ext, v.size, v.constant, v.global);
    }
    KF_REAL(RegisterFatBinaryEnd)(t->real);
}
}  // namespace

extern "C" {
void KF_ENTRY(ggml_kf_unregister_fatbin, __hipUnregisterFatBinary)(void ** h) {
    void ** r = files().on ? ((tu *) h)->real : h;
    if (r) {   // a .cu file never flushed was never registered
        KF_REAL(UnregisterFatBinary)(r);
    }
}

}  // extern "C"
