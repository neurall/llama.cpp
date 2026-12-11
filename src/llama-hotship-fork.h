#pragma once
// test: tests/test-hotship-fork.cpp (no GPU)
// fork: where the shipped hot map of a model is read (user 2026-11-28: the release ships hotmaps/<state section>.ini beside the program; a switch points
// elsewhere, e.g. a copy in another folder on W10). opt = --moe hot-ship=PATH: "0" no shipped map, a path ending in ".ini" that file, else a folder holding
// <name>.ini; no opt: <exe dir>hotmaps/<name>.ini. name = the state section with characters other than letters, digits, '-', '.', '_' as '_'.

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

static inline std::string llama_hotship_path_fork(const std::string & exe_dir, const char * opt, const std::string & section) {
    if (section.empty()) { return ""; }
    std::string name = section;
    for (char & c : name) { if (!isalnum((unsigned char) c) && c != '-' && c != '.' && c != '_') { c = '_'; } }
    if (opt != nullptr) {
        const std::string o = opt;
        if (o.empty() || o == "0") { return ""; }
        if (o.size() > 4 && o.compare(o.size() - 4, 4, ".ini") == 0) { return o; }
        const char last = o.back();
        return o + (last == '/' || last == '\\' ? "" : "/") + name + ".ini";
    }
    if (exe_dir.empty()) { return ""; }
    return exe_dir + "hotmaps/" + name + ".ini";
}

// own = the per-layer expert counts a start found (empty: none). While they hold fewer uses than the shipped map they get it added, so a thin or old profile
// does not hide it (user 2026-12-11: "otherwise shipped maps are useless"); the sum is saved as the user's own and then holds more, so it is added once.
// true: own changed.
static inline bool llama_hotship_mix_fork(std::vector<std::vector<uint64_t>> & own, const std::vector<std::vector<uint64_t>> & ship) {
    if (ship.empty()) { return false; }
    if (own.empty()) { own = ship; return true; }
    if (own.size() != ship.size()) { return false; }
    uint64_t n_own = 0, n_ship = 0;
    for (size_t il = 0; il < own.size(); ++il) {
        if (own[il].size() != ship[il].size()) { return false; }
        for (size_t e = 0; e < own[il].size(); ++e) { n_own += own[il][e]; n_ship += ship[il][e]; }
    }
    if (n_own >= n_ship) { return false; }
    for (size_t il = 0; il < own.size(); ++il) {
        for (size_t e = 0; e < own[il].size(); ++e) { own[il][e] += ship[il][e]; }
    }
    return true;
}

// the model's own name in a state section or a shipped file name: the lower-case words before ".gguf" and before the first quantization word
static inline std::vector<std::string> llama_hotship_stem_fork(const std::string & name) {
    std::vector<std::string> out;
    std::string w;
    for (size_t i = 0; i <= name.size(); ++i) {
        const char c = i < name.size() ? (char) tolower((unsigned char) name[i]) : '-';
        if (c != '-' && c != '_' && c != ' ') { w += c; continue; }
        const size_t g = w.find(".gguf");
        const bool last = g != std::string::npos;
        if (last) { w.resize(g); }
        const auto num = [&](const char * pre) { const size_t n = std::string(pre).size(); return w.size() > n && w.compare(0, n, pre) == 0 && isdigit((unsigned char) w[n]); };
        const bool quant = num("q") || num("iq") || num("tq") || num("tbq") || w == "ud" || w == "gsq" || w == "rco" || w == "mix" || w == "f16" || w == "bf16" ||
                           w == "f32" || w == "fp8" || w == "int8" || (w.size() > 3 && w.compare(w.size() - 3, 3, "bit") == 0);
        if (quant) { break; }
        if (!w.empty()) { out.push_back(w); }
        if (last) { break; }
        w.clear();
    }
    return out;
}

// how closely two names are one model: the words of the shorter stem when the longer starts with them (another quantization, a finetune), else 0
static inline int llama_hotship_family_fork(const std::string & a, const std::string & b) {
    const std::vector<std::string> x = llama_hotship_stem_fork(a), y = llama_hotship_stem_fork(b);
    const size_t n = x.size() < y.size() ? x.size() : y.size();
    for (size_t i = 0; i < n; ++i) {
        if (x[i] != y[i]) { return 0; }
    }
    return (int) n;
}
