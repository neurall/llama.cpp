#pragma once
// test: tests/test-hotship-fork.cpp (no GPU)
// fork: where the shipped hot map of a model is read (user 2026-11-28: the release ships hotmaps/<state section>.ini beside the program; a switch points
// elsewhere, e.g. a copy in another folder on W10). opt = --moe hot-ship=PATH: "0" no shipped map, a path ending in ".ini" that file, else a folder holding
// <name>.ini; no opt: <exe dir>hotmaps/<name>.ini. name = the state section with characters other than letters, digits, '-', '.', '_' as '_'.

#include <cctype>
#include <string>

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
