// fork: CUDA kernels from per-architecture kernel files beside the module: <module dir>/kernels/nv/<arch>/<source>.fatbin (user 2026-12-16;
// kernels/amd/ for HIP later).
//
// GPU code does not depend on the host OS (the W10 and Linux sm89 modules hold the same SASS under the same kernel names), so the kernels
// are built once per architecture on one machine and the Linux and Windows host libraries load the same files. Every .cu file's static
// initializer registers its embedded image with the CUDA runtime: __cudaRegisterFatBinary, __cudaRegisterFunction / __cudaRegisterVar per
// kernel and variable, __cudaRegisterFatBinaryEnd. The CUDA files are compiled with those names defined to the ggml_kf_* functions here
// (CMakeLists.txt, through -Xcompiler: nvcc drops -D of names starting with __cuda), which call the runtime's own: no symbol is overridden (W10's cudart.lib defines them in an object member, so a second
// definition in the module is a duplicate), and a static runtime works as well.
// Registration is held until the End call; by then the .cu file's kernel names are known, kernels/nv/kernels.idx names the source that holds
// them, and kernels/nv/<arch>/<source>.fatbin of every architecture folder present is registered in place of the embedded image, then the
// held calls are replayed against the real handle. No kernels/nv folder, no index entry or no file: the embedded image, as before.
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
        nv = std::filesystem::path(module_dir()) / "kernels" / "nv";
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
    tu *              t   = (tu *) h;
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
    for (const fn_reg & f : t->fns) {
        __cudaRegisterFunction(t->real, f.host_fun, f.device_fun, f.device_name, f.thread_limit, f.tid, f.bid, f.bdim, f.gdim, f.wsize);
    }
    for (const var_reg & v : t->vars) {
        __cudaRegisterVar(t->real, v.host_var, v.device_address, v.device_name, v.ext, v.size, v.constant, v.global);
    }
    __cudaRegisterFatBinaryEnd(t->real);
}

void ggml_kf_unregister_fatbin(void ** h) {
    __cudaUnregisterFatBinary(files().on ? ((tu *) h)->real : h);
}

}  // extern "C"
