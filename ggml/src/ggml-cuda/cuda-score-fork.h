#pragma once
// fork: which CUDA backend module fits the cards. The release ships one module per architecture (libggml-cuda-sm86.so, ...)
// and ggml_backend_load_best("cuda") loads the module with the highest ggml_backend_score(); 0 = cannot run every card
// (then the plain libggml-cuda.so is loaded, the module with all targets). Pure: the compiled list and the cards' compute
// capabilities in, the score out (tests/test-cuda-score-fork.cpp).

#include <string>
#include <vector>

// one CMAKE_CUDA_ARCHITECTURES entry: "86-real", "75-virtual", "120a-real", "89" (= real and virtual)
struct cuda_arch_entry_fork {
    int  cc      = 0;      // major * 10 + minor: 86, 120
    bool exact   = false;  // "a": arch-specific, runs only on that exact major.minor
    bool real    = false;  // a cubin: runs on the same major with an equal or newer minor
    bool virt    = false;  // PTX: the driver compiles it at start for any newer card
};

static inline std::vector<cuda_arch_entry_fork> cuda_arch_list_parse_fork(const std::string & s) {
    std::vector<cuda_arch_entry_fork> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find_first_of(",;", i);
        if (j == std::string::npos) { j = s.size(); }
        const std::string t = s.substr(i, j - i);
        i = j + 1;
        size_t k = 0;
        int cc = 0;
        while (k < t.size() && t[k] >= '0' && t[k] <= '9') { cc = cc * 10 + (t[k] - '0'); ++k; }
        if (cc == 0) { continue; }
        cuda_arch_entry_fork e;
        e.cc = cc;
        if (k < t.size() && (t[k] == 'a' || t[k] == 'f')) { e.exact = t[k] == 'a'; ++k; }
        const std::string kind = t.substr(k);
        e.real = kind.empty() || kind == "-real";
        e.virt = kind.empty() || kind == "-virtual";
        out.push_back(e);
    }
    return out;
}

// level a card gets from the list: 3 its own cubin, 2 a cubin of an older minor of its major, 1 PTX only (compiled at start), 0 nothing
static inline int cuda_arch_level_fork(const std::vector<cuda_arch_entry_fork> & list, int dev_cc) {
    int best = 0;
    for (const auto & e : list) {
        const bool same_major = e.cc / 10 == dev_cc / 10;
        if (e.real) {
            if (e.cc == dev_cc) { best = best > 3 ? best : 3; }
            else if (!e.exact && same_major && dev_cc > e.cc) { best = best > 2 ? best : 2; }
        }
        if (e.virt && (e.exact ? e.cc == dev_cc : dev_cc >= e.cc)) { best = best > 1 ? best : 1; }
    }
    return best;
}

// 0 when a card cannot run; else the weakest card's level first, then all cards' levels, then the smaller module (fewer targets)
static inline int cuda_variant_score_fork(const std::string & archs, const std::vector<int> & dev_cc) {
    const auto list = cuda_arch_list_parse_fork(archs);
    if (list.empty() || dev_cc.empty()) { return 0; }
    int lo = 3, sum = 0;
    for (int d : dev_cc) {
        const int l = cuda_arch_level_fork(list, d);
        if (l == 0) { return 0; }
        lo = lo < l ? lo : l;
        sum += l;
    }
    const int n = (int) list.size();
    return lo * 10000 + sum * 100 + (100 - (n < 99 ? n : 99));
}

// HIP: a code object runs only on its exact gfx (no PTX-like fallback), so a card is covered only when its gfx name is in the module's
// CMAKE_HIP_ARCHITECTURES ("gfx1100;gfx1101"); feature suffixes (":xnack-", ":sramecc+") are cut on both sides. Same score shape as CUDA:
// 0 when a card cannot run (the loader then takes the plain libggml-hip.so), else the module with the fewest targets wins
static inline std::string hip_gfx_base_fork(const std::string & s) {
    const size_t c = s.find(':');
    std::string b = c == std::string::npos ? s : s.substr(0, c);
    while (!b.empty() && (b.back() == ' ' || b.back() == '\n')) { b.pop_back(); }
    while (!b.empty() && b.front() == ' ') { b.erase(0, 1); }
    return b;
}
static inline int hip_variant_score_fork(const std::string & archs, const std::vector<std::string> & dev_gfx) {
    std::vector<std::string> list;
    size_t i = 0;
    while (i < archs.size()) {
        size_t j = archs.find_first_of(",;", i);
        if (j == std::string::npos) { j = archs.size(); }
        const std::string g = hip_gfx_base_fork(archs.substr(i, j - i));
        if (!g.empty()) { list.push_back(g); }
        i = j + 1;
    }
    if (list.empty() || dev_gfx.empty()) { return 0; }
    for (const auto & d : dev_gfx) {
        bool found = false;
        for (const auto & g : list) { found = found || g == hip_gfx_base_fork(d); }
        if (!found) { return 0; }
    }
    const int n = (int) list.size();
    return 3 * 10000 + 3 * (int) dev_gfx.size() * 100 + (100 - (n < 99 ? n : 99));
}
