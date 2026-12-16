// fork: Vulkan shaders from kernel files beside the module: <module dir>/kernels/vk/<shader>.spv (user 2026-12-16: the kernels of every backend
// are files built once on PC1 and shared by the Linux and Windows host libraries). A module built with GGML_VULKAN_KERNEL_FILES embeds per shader
// only the tag "GGMLKF:<shader name>" (vulkan-shaders-gen --kernel-files) and its real size; the file is read at the first pipeline that uses it.
// Its own file: ggml-vulkan.cpp cannot include windows.h.

#include "../ggml-module-dir-fork.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// data / size of one shader as ggml-vulkan.cpp holds it: embedded SPIR-V is left as it is, a tag "GGMLKF:<name>:<FNV-1a 64 hex>" is replaced by the file's
// bytes. False when the file is missing or is not this build's shader (size or hash differ: a file of other shader code or a cut copy would run with
// other push constants or bindings, wrong results rather than an error)
bool ggml_vk_kernel_file_fork(const void ** data, size_t * size) {
    static const char tag[] = "GGMLKF:";
    if (*data == nullptr || memcmp(*data, tag, sizeof(tag) - 1) != 0) {
        return true;
    }
    const std::string t    = (const char *) *data + sizeof(tag) - 1;
    const size_t      c    = t.rfind(':');
    const std::string name = t.substr(0, c);
    const uint64_t    want = c == std::string::npos ? 0 : strtoull(t.c_str() + c + 1, nullptr, 16);
    static std::mutex                                         mtx;   // pipelines are compiled on several threads
    static std::unordered_map<std::string, std::vector<char>> files;   // read once per process, kept: devices share them
    std::lock_guard<std::mutex> lock(mtx);
    auto it = files.find(name);
    if (it == files.end()) {
        const auto        path = std::filesystem::path(ggml_module_dir_fork()) / "kernels" / "vk" / (name + ".spv");
        std::ifstream     f(path, std::ios::binary);
        std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        uint64_t          h = 14695981039346656037ULL;
        for (char x : b) {
            h = (h ^ (unsigned char) x) * 1099511628211ULL;
        }
        if (b.size() != *size || h != want) {
            fprintf(stderr, "ggml_vulkan: kernel file %s is %s (%zu bytes, hash %016llx; this build's shader: %zu bytes, %016llx)\n", path.string().c_str(),
                    b.empty() ? "missing" : "of other shader code", b.size(), (unsigned long long) h, *size, (unsigned long long) want);
            return false;
        }
        it = files.emplace(name, std::move(b)).first;
    }
    *data = it->second.data();
    *size = it->second.size();
    return true;
}
