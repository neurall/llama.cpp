// fork: CUDA kernels from per-architecture kernel files beside the module: <module dir>/nv/<arch>/<source>.fatbin (user 2026-12-16).
//
// GPU code does not depend on the host OS (the W10 and Linux sm89 modules hold the same SASS under the same kernel names), so the kernels
// are built once per architecture on one machine and the Linux and Windows host libraries load the same files. Every .cu file's static
// initializer registers its embedded image with the CUDA runtime: __cudaRegisterFatBinary, __cudaRegisterFunction / __cudaRegisterVar per
// kernel and variable, __cudaRegisterFatBinaryEnd. This file defines those functions inside the module (they win over cudart's: the
// module's own definition binds first on Linux, and on Windows the import library is only used for symbols nothing else defines).
// Registration is held until the End call; by then the .cu file's kernel names are known, nv/kernels.idx names the source that holds
// them, and nv/<arch>/<source>.fatbin of every architecture folder present is registered in place of the embedded image, then the
// held calls are replayed against the real handle. No nv folder, no index entry or no file: the embedded image, as before.
// Runs inside the module's static initialization (on Windows under the loader lock): file reads only, no CUDA call.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

#include <cuda_runtime_api.h>   // CUDART_VERSION: the cudart DLL name on Windows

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

using reg_fb_t  = void ** (*)(void *);
using reg_end_t = void (*)(void **);
using unreg_t   = void (*)(void **);
using reg_fn_t  = void (*)(void **, const char *, char *, const char *, int, void *, void *, void *, void *, int *);
using reg_var_t = void (*)(void **, char *, char *, const char *, int, size_t, int, int);

void * real_sym(const char * name) {
#ifdef _WIN32
    char dll[32];
    snprintf(dll, sizeof dll, "cudart64_%d.dll", CUDART_VERSION / 1000);
    HMODULE m = GetModuleHandleA(dll);
    void * p = m ? (void *) GetProcAddress(m, name) : nullptr;
#else
    void * p = dlsym(RTLD_NEXT, name);
#endif
    if (!p) {
        fprintf(stderr, "ggml-cuda: %s not found in the shared CUDA runtime: kernel files need cudart as a shared library\n", name);
        abort();
    }
    return p;
}

std::string module_dir() {
#ifdef _WIN32
    HMODULE h = nullptr;
    char    path[MAX_PATH] = {};
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR) &module_dir, &h) ||
        !GetModuleFileNameA(h, path, MAX_PATH)) {
        return "";
    }
    return std::filesystem::path(path).parent_path().string();
#else
    Dl_info info{};
    if (!dladdr((void *) &module_dir, &info) || !info.dli_fname) {
        return "";
    }
    return std::filesystem::path(info.dli_fname).parent_path().string();
#endif
}

struct kfiles {
    bool                                                      on = false;
    std::filesystem::path                                     nv;
    std::vector<std::string>                                  archs;      // the architecture folders present (sm86, sm120a, ...)
    std::unordered_map<std::string, std::vector<std::string>> sources;    // kernel name -> the sources that define it
    int                                                       used = 0, embedded = 0;

    kfiles() {
        const char * off = getenv("GGML_CUDA_KERNEL_FILES");   // 0: the embedded images, whatever lies beside the module
        if (off && strcmp(off, "0") == 0) {
            return;
        }
        nv = std::filesystem::path(module_dir()) / "nv";
        std::error_code ec;
        if (!std::filesystem::is_directory(nv, ec)) {
            return;
        }
        for (const auto & e : std::filesystem::directory_iterator(nv, ec)) {
            if (e.is_directory()) {
                archs.push_back(e.path().filename().string());
            }
        }
        std::ifstream idx(nv / "kernels.idx");   // lines "<source> <kernel name>"
        std::string   src, name;
        while (idx >> src >> name) {
            sources[name].push_back(src);
        }
        on = !archs.empty() && !sources.empty();
        if (on) {
            std::string a;
            for (const std::string & x : archs) { a += (a.empty() ? "" : ",") + x; }
            fprintf(stderr, "ggml-cuda: kernels from %s (%s; %zu kernel names indexed)\n", nv.string().c_str(), a.c_str(), sources.size());
        }
    }

    // the source that defines every kernel of this .cu file; empty when the index does not know them or they point at different sources
    std::string source_of(const tu & t) const {
        std::string pick;
        for (const fn_reg & f : t.fns) {
            auto it = sources.find(f.device_name);
            if (it == sources.end()) {
                return "";
            }
            if (pick.empty() && it->second.size() == 1) {
                pick = it->second[0];
            }
        }
        if (pick.empty()) {
            return "";
        }
        for (const fn_reg & f : t.fns) {
            const auto & s = sources.find(f.device_name)->second;
            if (std::find(s.begin(), s.end(), pick) == s.end()) {
                return "";
            }
        }
        return pick;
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

}  // namespace

extern "C" {

void ** __cudaRegisterFatBinary(void * fat_cubin) {
    static auto real = (reg_fb_t) real_sym("__cudaRegisterFatBinary");
    if (!files().on) {
        return real(fat_cubin);
    }
    tu * t      = new tu;
    t->wrapper  = fat_cubin;
    return (void **) t;
}

void __cudaRegisterFunction(void ** h, const char * host_fun, char * device_fun, const char * device_name, int thread_limit, void * tid, void * bid,
                            void * bdim, void * gdim, int * wsize) {
    static auto real = (reg_fn_t) real_sym("__cudaRegisterFunction");
    if (!files().on) {
        real(h, host_fun, device_fun, device_name, thread_limit, tid, bid, bdim, gdim, wsize);
        return;
    }
    ((tu *) h)->fns.push_back({ host_fun, device_fun, device_name, thread_limit, tid, bid, bdim, gdim, wsize });
}

void __cudaRegisterVar(void ** h, char * host_var, char * device_address, const char * device_name, int ext, size_t size, int constant, int global) {
    static auto real = (reg_var_t) real_sym("__cudaRegisterVar");
    if (!files().on) {
        real(h, host_var, device_address, device_name, ext, size, constant, global);
        return;
    }
    ((tu *) h)->vars.push_back({ host_var, device_address, device_name, ext, size, constant, global });
}

void __cudaRegisterFatBinaryEnd(void ** h) {
    static auto real_end = (reg_end_t) real_sym("__cudaRegisterFatBinaryEnd");
    if (!files().on) {
        real_end(h);
        return;
    }
    static auto real_reg = (reg_fb_t) real_sym("__cudaRegisterFatBinary");
    static auto real_fn  = (reg_fn_t) real_sym("__cudaRegisterFunction");
    static auto real_var = (reg_var_t) real_sym("__cudaRegisterVar");
    tu *        t        = (tu *) h;
    void *      w        = t->wrapper;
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
    t->real = real_reg(w);
    for (const fn_reg & f : t->fns) {
        real_fn(t->real, f.host_fun, f.device_fun, f.device_name, f.thread_limit, f.tid, f.bid, f.bdim, f.gdim, f.wsize);
    }
    for (const var_reg & v : t->vars) {
        real_var(t->real, v.host_var, v.device_address, v.device_name, v.ext, v.size, v.constant, v.global);
    }
    real_end(t->real);
}

void __cudaUnregisterFatBinary(void ** h) {
    static auto real = (unreg_t) real_sym("__cudaUnregisterFatBinary");
    real(files().on ? ((tu *) h)->real : h);
}

}  // extern "C"

