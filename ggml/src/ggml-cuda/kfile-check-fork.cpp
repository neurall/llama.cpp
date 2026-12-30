// fork: the kernel files load on every platform and architecture, checked from the files alone (no GPU, no run of the library).
// Every kernel name a GPU library registers (a Linux .so or a Windows .dll, both read as bytes: the names are string constants in .rodata /
// .rdata) must match a kernels.idx entry by the loader's own neutral form (kfile-neutral-fork.h), and that entry's source must have a file
// in every architecture folder; the library must be of the kernels' device code (the idx "rev" stamp appears in it).
// Usage: ggml-kfile-check [<library> <kernels/nv|amd folder>]... ; no arguments: the GPU libraries beside the tool and their kernels/
// folders, none present: nothing to check (passes). Run by the ggml-cuda/ggml-hip-kernel-files targets after every kernel build.
#include "kfile-neutral-fork.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// the byte ranges of the library's constant-data sections (ELF .rodata*, PE .rdata); the whole file when the format is unknown
static std::vector<std::pair<size_t, size_t>> const_sections(const std::string & b) {
    std::vector<std::pair<size_t, size_t>> r;
    auto u16 = [&](size_t o) { uint16_t v; memcpy(&v, b.data() + o, 2); return (size_t) v; };
    auto u32 = [&](size_t o) { uint32_t v; memcpy(&v, b.data() + o, 4); return (size_t) v; };
    auto u64 = [&](size_t o) { uint64_t v; memcpy(&v, b.data() + o, 8); return (size_t) v; };
    if (b.size() > 64 && b.compare(0, 4, "\x7f" "ELF") == 0 && b[4] == 2) {
        const size_t shoff = u64(0x28), shentsize = u16(0x3a), shnum = u16(0x3c), shstrndx = u16(0x3e);
        const size_t strtab = u64(shoff + shstrndx * shentsize + 0x18);
        for (size_t i = 0; i < shnum; i++) {
            const size_t h = shoff + i * shentsize;
            const std::string name = b.c_str() + strtab + u32(h);
            if (name.compare(0, 7, ".rodata") == 0) r.push_back({ u64(h + 0x18), u64(h + 0x20) });
        }
    } else if (b.size() > 0x40 && b.compare(0, 2, "MZ") == 0) {
        const size_t pe = u32(0x3c), nsec = u16(pe + 6), opt = u16(pe + 20);
        for (size_t i = 0; i < nsec; i++) {
            const size_t h = pe + 24 + opt + i * 40;
            if (b.compare(h, 6, ".rdata") == 0) r.push_back({ u32(h + 20), u32(h + 16) });
        }
    }
    if (r.empty()) r.push_back({ 0, b.size() });
    return r;
}

static int check(const fs::path & lib, const fs::path & dir) {
    std::ifstream f(lib, std::ios::binary);
    const std::string b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::set<std::string> host;   // the registered kernel names: NUL-terminated mangled names in the constant data
    for (const auto & [off, size] : const_sections(b)) {
        for (size_t i = off; i + 4 < off + size && i + 4 < b.size(); i++) {
            if (b[i] != '_' || b[i + 1] != 'Z' || (i > off && b[i - 1] != '\0')) continue;
            size_t e = i;
            while (e < b.size() && (isalnum((unsigned char) b[e]) || b[e] == '_' || b[e] == '$' || b[e] == '.')) e++;
            if (e < b.size() && b[e] == '\0' && e - i > 4) host.insert(b.substr(i, e - i));
        }
    }
    std::map<std::string, std::set<std::string>> srcs;   // neutral form -> sources defining it
    std::ifstream idx(dir / "kernels.idx");
    std::string   src, name, rev;
    while (idx >> src >> name) {
        if (src == "rev") { rev = name; continue; }
        const size_t slash = src.find('/');
        srcs[ggml_kf_neutral(name)].insert(slash == std::string::npos ? src : src.substr(slash + 1));
    }
    std::vector<fs::path> archs;
    for (const auto & e : fs::directory_iterator(dir)) if (e.is_directory()) archs.push_back(e.path());
    int bad = 0;
    auto say = [&](const std::string & m) { if (bad++ < 12) fprintf(stderr, "  %s\n", m.c_str()); };
    if (rev.empty() || b.find(rev) == std::string::npos) say("the library is not of the kernels' device code (kernels.idx rev " + rev + ")");
    // CUB's host dispatch refuses a device code version missing from the host's __CUDA_ARCH_LIST__ (invalid device function): the list, in
    // CUB's namespace name (_V_300403_SM_750_800_..._), must hold every folder from its lowest entry up (an 8 GB laptop build of 75-virtual had 750
    // alone, every sm89 kernel file failed; sm70 lies below the list on purpose: its CUB kernels are CUDA 12's)
    std::set<int> cub;
    for (size_t p = b.find("_V_"); p != std::string::npos; p = b.find("_V_", p + 3)) {   // <len>_V_<version>_SM_<arch>_<arch>... in a mangled name
        size_t d = p;
        while (d > 0 && isdigit((unsigned char) b[d - 1])) d--;
        const size_t len = d < p ? strtoul(b.c_str() + d, nullptr, 10) : 0;
        const std::string id = len ? b.substr(p, len) : "";
        const size_t sm = id.find("_SM_");
        if (sm == std::string::npos) continue;
        std::set<int> l;
        for (size_t q = sm + 4; q < id.size();) {
            l.insert(atoi(id.c_str() + q));
            const size_t u = id.find('_', q);
            q = u == std::string::npos ? id.size() : u + 1;
        }
        if (l.size() > cub.size()) cub = l;
    }
    if (!cub.empty() && dir.filename() == "nv") {
        for (const fs::path & a : archs) {
            const int v = atoi(a.filename().string().c_str() + 2) * 10;   // sm120a -> 1200
            if (v >= *cub.begin() && !cub.count(v)) say("the library's CUB architecture list lacks " + a.filename().string() + ": CUB refuses its kernels (build the host code with every kernel-file architecture)");
        }
    }
    size_t matched = 0;
    std::set<std::string> forms;
    for (const std::string & h : host) forms.insert(ggml_kf_neutral(h));
    for (const std::string & h : host) {
        // a name prefix the host code matches by (_Z15flash_attn_tileI), not a kernel; by the neutral form: clang writes the kernels as _ZL15flash_attn_tileI...
        const std::string f = ggml_kf_neutral(h);
        const auto nx = forms.upper_bound(f);
        if (nx != forms.end() && nx->compare(0, f.size(), f) == 0) continue;
        const auto it = srcs.find(f);
        if (it == srcs.end()) { say("not in kernels.idx: " + h.substr(0, 160)); continue; }
        matched++;
        for (const fs::path & a : archs) {
            bool found = false;
            for (const std::string & s : it->second) found |= fs::exists(a / (s + ".fatbin")) || fs::exists(a / (s + ".hsaco"));
            if (!found) say("no file in " + a.filename().string() + " for " + h.substr(0, 120));
        }
    }
    printf("%s: %zu kernel names, %zu matched, %zu architecture folders of %s: %s\n", lib.filename().string().c_str(), host.size(), matched,
           archs.size(), dir.string().c_str(), bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}

int main(int argc, char ** argv) {
    std::vector<std::pair<fs::path, fs::path>> jobs;
    for (int i = 1; i + 1 < argc; i += 2) jobs.push_back({ argv[i], argv[i + 1] });
    if (argc == 1) {
        const fs::path here = fs::absolute(argv[0]).parent_path();
        for (const char * l : { "libggml-cuda.so", "ggml-cuda.dll" }) if (fs::exists(here / l) && fs::exists(here / "kernels/nv/kernels.idx")) jobs.push_back({ here / l, here / "kernels/nv" });
        for (const char * l : { "libggml-hip.so", "ggml-hip.dll" }) if (fs::exists(here / l) && fs::exists(here / "kernels/amd/kernels.idx")) jobs.push_back({ here / l, here / "kernels/amd" });
        if (jobs.empty()) { printf("no GPU library with kernel files beside the test: nothing to check\n"); return 0; }
    }
    int rc = 0;
    for (const auto & [l, d] : jobs) rc |= check(l, d);
    return rc;
}
