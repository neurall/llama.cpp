#pragma once
// fork: the folder of the module (DLL or .so) this code is linked into: the kernel files of every backend live in kernels/ beside it
// (kernels/nv, kernels/amd, kernels/vk; user 2026-12-16). Static, so the address taken is this module's own copy.

#include <filesystem>
#include <string>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

static std::string ggml_module_dir_fork() {
#ifdef _WIN32
    HMODULE h = nullptr;
    char    path[MAX_PATH] = {};
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR) &ggml_module_dir_fork, &h) ||
        !GetModuleFileNameA(h, path, MAX_PATH)) {
        return "";
    }
    return std::filesystem::path(path).parent_path().string();
#else
    Dl_info info{};
    if (!dladdr((void *) &ggml_module_dir_fork, &info) || !info.dli_fname) {
        return "";
    }
    return std::filesystem::path(info.dli_fname).parent_path().string();
#endif
}
