// fork: CUDA kernels from per-architecture kernel files beside the module: <module dir>/kernels/nv/<arch>/<source>.fatbin (user 2026-12-16;
// kernels/amd/ for HIP later).
//
// GPU code does not depend on the host OS (the W10 and Linux sm89 modules hold the same SASS under the same kernel names), so the kernels
// are built once per architecture on one machine and the Linux and Windows host libraries load the same files. Every .cu file's static
// initializer registers its embedded image with the CUDA runtime: __cudaRegisterFatBinary, __cudaRegisterFunction / __cudaRegisterVar per
// kernel and variable, __cudaRegisterFatBinaryEnd. The CUDA files are compiled with those names defined to the ggml_kf_* functions here
// (CMakeLists.txt, through -Xcompiler: nvcc drops -D of names starting with __cuda), which call the runtime's own: no symbol is overridden (W10's cudart.lib defines them in an object member, so a second
// definition in the module is a duplicate), and a static runtime works as well.
// Registration is held until the End call; by then the .cu file's kernel names are known, kernels/nv/kernels.idx (matched in an
// OS-neutral form: Windows mangles int64_t / size_t as x / y, Linux as l / m) names the source that holds
// them, and kernels/nv/<arch>/<source>.fatbin of the architectures of the cards present is registered in place of the embedded image (at ggml_kf_flush_fork), then the
// held calls are replayed against the real handle. No kernels/nv folder, no index entry or no file: the embedded image, as before.
// Runs inside the module's static initialization (on Windows under the loader lock): file reads only, no CUDA call.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../ggml-module-dir-fork.h"

#include <cuda_runtime_api.h>

// the runtime's registration calls (crt/host_runtime.h; the pointer arguments of the launch bounds are opaque here)
extern "C" {
void ** __cudaRegisterFatBinary(void * fat_cubin);
void    __cudaRegisterFatBinaryEnd(void ** h);
void    __cudaUnregisterFatBinary(void ** h);
void    __cudaRegisterFunction(void ** h, const char * host_fun, char * device_fun, const char * device_name, int thread_limit, void * tid, void * bid,
                               void * bdim, void * gdim, int * wsize);
void    __cudaRegisterVar(void ** h, char * host_var, char * device_address, const char * device_name, int ext, size_t size, int constant, int global);
}

namespace {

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
    std::filesystem::path                                     nv;
    std::vector<std::string>                                  archs;      // the architecture folders present (sm86, sm120a, ...)
    struct entry { std::string name; std::vector<std::string> srcs; bool ambiguous = false; };   // the name in the files, the sources defining it
    std::unordered_map<std::string, entry> names;   // keyed by the OS-neutral form (neutral()); two different names with one form: ambiguous
    int                                                       used = 0, embedded = 0;

    kfiles() {
        const char * off = getenv("GGML_CUDA_KERNEL_FILES");   // 0: the embedded images, whatever lies beside the module
        if (off && strcmp(off, "0") == 0) {
            return;
        }
        const std::string dir = ggml_module_dir_fork();
        nv = std::filesystem::path(dir) / "kernels" / "nv";
        std::error_code ec;
        if (!std::filesystem::is_directory(nv, ec)) {
            if (std::filesystem::is_directory(std::filesystem::path(dir) / "kernels", ec) || (off && strcmp(off, "debug") == 0)) {
                fprintf(stderr, "ggml-cuda: no kernel folder %s: the embedded images\n", nv.string().c_str());
            }
            return;
        }
        for (const auto & e : std::filesystem::directory_iterator(nv, ec)) {
            if (e.is_directory()) {
                archs.push_back(e.path().filename().string());
            }
        }
        std::ifstream idx(nv / "kernels.idx");   // lines "<source> <symbol name>": kernels and device variables of the files
        std::string   src, name;
        while (idx >> src >> name) {
            entry & e = names[neutral(name)];
            e.ambiguous |= !e.name.empty() && e.name != name;
            e.name = name;
            e.srcs.push_back(src);   // a name in several sources: templates and tables each .cu file compiles for itself
        }
        on = !archs.empty() && !names.empty();
        if (!on) {
            fprintf(stderr, "ggml-cuda: kernel folder %s unused (%zu architecture folders, %zu names in kernels.idx): the embedded images\n",
                    nv.string().c_str(), archs.size(), names.size());
        }
    }

    // the OS-neutral form of a mangled name: int64_t and size_t are long / unsigned long on Linux (l, m) and long long / unsigned long long on
    // Windows (x, y), the only difference between the two compilers' names of one kernel (sm89 modules of W10 and Linux, 2026-12-16).
    // Replacing every x and y also touches identifiers, the same way on both sides, so equal forms still mean the same kernel
    // Two build-specific parts are taken out as well: the 8-digit hashes nvcc puts in the names of file-local kernels (_GLOBAL__N__<hash>_<n>_<file>_cu_<hash>,
    // _INTERNAL_ likewise: they follow the source path and content, so they differ between the build trees), and CUB's versioned namespace with the target architecture
    // (<length>_V_300403_SM_750 in a compute_75 host build, SM_890 in the sm89 file), whose length prefix changes with it.
    static std::string neutral(std::string n) {
        for (char & c : n) {
            c = c == 'x' ? 'l' : c == 'y' ? 'm' : c;
        }
        for (const char * tag : { "_GLOBAL__N__", "_INTERNAL_" }) {
            for (size_t p = n.find(tag); p != std::string::npos; p = n.find(tag, p + 1)) {
                for (size_t i = p + strlen(tag); i < n.size() && i < p + strlen(tag) + 8 && isxdigit((unsigned char) n[i]); i++) {
                    n[i] = '0';
                }
                const size_t c = n.find("_cu_", p);   // <tag><hash>_<length>_<file>_cu_<hash>: the second one follows the file's content
                for (size_t i = c + 4; c != std::string::npos && c < p + 80 && i < n.size() && i < c + 12 && isxdigit((unsigned char) n[i]); i++) {
                    n[i] = '0';
                }
            }
        }
        for (size_t p = n.find("_V_"); p != std::string::npos; p = n.find("_V_", p + 1)) {
            size_t b = p;
            while (b > 0 && isdigit((unsigned char) n[b - 1])) b--;
            const size_t e = b == p ? 0 : p + strtoul(n.c_str() + b, nullptr, 10);   // the namespace ends where its length prefix says
            if (e == 0 || e > n.size() || n.substr(p, e - p).find("_SM_") == std::string::npos) continue;
            n.replace(b, e - b, "_V_SM_");
            p = b;
        }
        return n;
    }

    // the index entry of a registered name; nullptr when the index does not know it or the name is ambiguous
    const entry * find(const char * name) const {
        auto it = names.find(neutral(name));
        return it == names.end() || it->second.ambiguous ? nullptr : &it->second;
    }

    // a source that defines every kernel of this .cu file; empty when the index misses one or no source holds them all
    std::string source_of(const tu & t) const {
        std::vector<std::string> common;
        bool first = true;
        for (const fn_reg & f : t.fns) {
            const entry * e = find(f.device_name);
            if (!e) {
                return "";
            }
            if (first) {
                common = e->srcs;
                first  = false;
            } else {
                std::vector<std::string> keep;
                for (const std::string & c : common) {
                    if (std::find(e->srcs.begin(), e->srcs.end(), c) != e->srcs.end()) {
                        keep.push_back(c);
                    }
                }
                common.swap(keep);
            }
            if (common.empty()) {
                return "";
            }
        }
        return common.empty() ? "" : common[0];
    }

    // every architecture's file of this source in one fatbin (the driver takes each card's own cubin); empty when no file exists
    std::vector<char> image(const std::string & src) const {
        std::vector<char> payload;
        for (const std::string & a : archs) {
            std::ifstream f(nv / a / (src + ".fatbin"), std::ios::binary);
            if (!f) {
                continue;
            }
            std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            uint32_t magic = 0;
            uint16_t hs    = 0;
            if (b.size() < 16) {
                continue;
            }
            memcpy(&magic, b.data(), 4);
            memcpy(&hs, b.data() + 6, 2);
            if (magic != 0xBA55ED50u || hs > b.size()) {
                continue;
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
};

kfiles & files() {
    static kfiles k;
    return k;
}

// the architecture folder whose cubins run on a card of compute capability major.minor: an arch-specific folder (sm120a) only on its exact
// capability, a plain one (sm86) on any card of its major with an equal or higher minor (SASS runs forward within a major); the closest wins, "" for none
std::string pick_arch_folder(const std::vector<std::string> & folders, int major, int minor) {
    std::string best;
    int         best_minor = -1;
    for (const std::string & f : folders) {
        if (f.size() < 4 || f.compare(0, 2, "sm") != 0) continue;
        const bool   specific = !isdigit((unsigned char) f.back());
        const std::string d   = f.substr(2, f.size() - 2 - (specific ? 1 : 0));
        if (d.size() < 2 || d.find_first_not_of("0123456789") != std::string::npos) continue;
        const int fmaj = atoi(d.substr(0, d.size() - 1).c_str()), fmin = d.back() - '0';
        if (fmaj != major || fmin > minor || (specific && fmin != minor)) continue;
        if (fmin > best_minor || (fmin == best_minor && specific)) { best = f; best_minor = fmin; }
    }
    return best;
}

std::vector<tu *> & pending() {   // .cu files registered at static initialization, waiting for ggml_kf_flush_fork
    static std::vector<tu *> p;
    return p;
}

void finish(tu * t);

}  // namespace

extern "C" {

void ** ggml_kf_register_fatbin(void * fat_cubin) {
    if (!files().on) {
        return __cudaRegisterFatBinary(fat_cubin);
    }
    tu * t     = new tu;
    t->wrapper = fat_cubin;
    return (void **) t;
}

void ggml_kf_register_function(void ** h, const char * host_fun, char * device_fun, const char * device_name, int thread_limit, void * tid, void * bid,
                               void * bdim, void * gdim, int * wsize) {
    if (!files().on) {
        __cudaRegisterFunction(h, host_fun, device_fun, device_name, thread_limit, tid, bid, bdim, gdim, wsize);
        return;
    }
    ((tu *) h)->fns.push_back({ host_fun, device_fun, device_name, thread_limit, tid, bid, bdim, gdim, wsize });
}

void ggml_kf_register_var(void ** h, char * host_var, char * device_address, const char * device_name, int ext, size_t size, int constant, int global) {
    if (!files().on) {
        __cudaRegisterVar(h, host_var, device_address, device_name, ext, size, constant, global);
        return;
    }
    ((tu *) h)->vars.push_back({ host_var, device_address, device_name, ext, size, constant, global });
}

void ggml_kf_register_fatbin_end(void ** h) {
    if (!files().on) {
        __cudaRegisterFatBinaryEnd(h);
        return;
    }
    pending().push_back((tu *) h);   // registered at ggml_kf_flush_fork, when the cards are known (no CUDA call here: on Windows this runs under the loader lock)
}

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
    if (cudaGetDeviceCount(&n) == cudaSuccess) {
        for (int d = 0; d < n; d++) {
            int maj = 0, min = 0;
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d);
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d);
            const std::string f = pick_arch_folder(k.archs, maj, min);
            said += (said.empty() ? "" : ", ") + std::string("CUDA") + std::to_string(d) + " " + std::to_string(maj) + "." + std::to_string(min) + ": " + (f.empty() ? "none" : f);
            if (!f.empty() && std::find(use.begin(), use.end(), f) == use.end()) use.push_back(f);
        }
    }
    k.archs = use;
    fprintf(stderr, "ggml-cuda: kernels from %s (%s; %zu names indexed)\n", k.nv.string().c_str(), said.c_str(), k.names.size());
    for (tu * t : pending()) {
        finish(t);
    }
    pending().clear();
}

}  // extern "C"

namespace {
void finish(tu * t) {
    void *            w   = t->wrapper;
    const std::string src = files().source_of(*t);
    if (!src.empty()) {
        t->img = files().image(src);
    }
    if (!t->img.empty()) {
        t->nw      = *(fatbin_wrapper *) t->wrapper;
        t->nw.data = t->img.data();
        w          = &t->nw;
        ++files().used;
    } else if (!t->fns.empty()) {
        ++files().embedded;
        fprintf(stderr, "ggml-cuda: no kernel file for %s (%zu kernels): the embedded image\n", t->fns[0].device_name, t->fns.size());
    }
    t->real = __cudaRegisterFatBinary(w);
    const bool from_file = w == &t->nw;   // the file's names (Linux mangling) replace this compiler's in every lookup by name
    auto name_in = [&](const char * n) -> const char * {
        const auto * e = from_file ? files().find(n) : nullptr;
        return e ? e->name.c_str() : n;
    };
    for (const fn_reg & f : t->fns) {
        const char * n = name_in(f.device_name);
        __cudaRegisterFunction(t->real, f.host_fun, (char *) n, n, f.thread_limit, f.tid, f.bid, f.bdim, f.gdim, f.wsize);
    }
    for (const var_reg & v : t->vars) {
        const char * n = name_in(v.device_name);
        __cudaRegisterVar(t->real, v.host_var, (char *) n, n, v.ext, v.size, v.constant, v.global);
    }
    __cudaRegisterFatBinaryEnd(t->real);
}
}  // namespace

extern "C" {
void ggml_kf_unregister_fatbin(void ** h) {
    void ** r = files().on ? ((tu *) h)->real : h;
    if (r) {   // a .cu file never flushed was never registered
        __cudaUnregisterFatBinary(r);
    }
}

}  // extern "C"
