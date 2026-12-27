// fork: the compiler-neutral form of mangled kernel names, shared by the loader (kfile-fork.cpp) and the load check (kfile-check-fork.cpp: ggml-kfile-check)
#pragma once

#include <vector>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <string>

// the compiler-neutral form of a mangled kernel name: what the host library's compiler (nvcc with gcc or MSVC, clang host-only on Windows)
// and the kernel files' nvcc may name differently is taken out, the rest kept token by token:
//  - int64_t / size_t: l / m on Linux, x / y on Windows;
//  - nvcc puts upstream's static device functions in a per-file namespace (<len>_INTERNAL_<hash>_<n>_<file>_cu_<hash>, the hashes follow the
//    tree), clang marks them with an L (_ZL10name, ns L10name): both dropped, with the nesting marks N and E and the substitution after an N
//    (NS0_name: the namespace named again); every other substitution S<n>_ is S_ (the dropped namespace shifts their numbers);
//  - nvcc's anonymous namespace (_GLOBAL__N__<hash>...) is clang's _GLOBAL__N_1; CUB's versioned namespace keeps its CCCL version, not the
//    architecture list (_V_300403_SM_750_860 in a host build, SM_860 in an sm86 file);
//  - libcu++'s __hidden namespace (_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE: reverse_iterator and other CPO friends) exists for some host
//    compilers only (W10's nvcc with MSVC has it, the Linux kernel files do not): dropped.
// Two kernels of one source with one form would be ambiguous: none in the release index (fork/xwin, 12-17: 11656 clang names, 0 missing)
static inline std::string ggml_kf_neutral(const std::string & n) {
    if (n.compare(0, 2, "_Z") != 0) {
        return n;   // a variable's plain name
    }
    auto lm = [](char c) { return c == 'x' ? 'l' : c == 'y' ? 'm' : c; };
    std::string o;
    bool        prev_ident = false;
    for (size_t i = 0; i < n.size();) {
        const char c   = n[i];
        const bool was = prev_ident;
        prev_ident     = false;
        const bool digit_next = i + 1 < n.size() && isdigit((unsigned char) n[i + 1]);
        if (c == 'L' && i + 1 < n.size() && (isalpha((unsigned char) n[i + 1]) ||
                                             (digit_next && !(i >= 2 && n.compare(i - 2, 2, "_Z") == 0) && !(i >= 1 && n[i - 1] == 'N') && !was))) {
            const size_t e = n.find('E', i);   // a literal L<type><value>E (an enum type is a name)
            if (e == std::string::npos) break;
            for (size_t k = i; k <= e; k++) o += lm(n[k]);
            i = e + 1;
            continue;
        }
        if (isdigit((unsigned char) c)) {
            size_t j = i;
            while (j < n.size() && isdigit((unsigned char) n[j])) j++;
            const size_t len = strtoul(n.c_str() + i, nullptr, 10);
            std::string  id  = n.substr(j, len);
            i                = j + len;
            if (id.compare(0, 10, "_INTERNAL_") == 0 || id == "__hidden") continue;
            if (id.compare(0, 11, "_GLOBAL__N_") == 0) id = "_GLOBAL__N_";
            if (id.compare(0, 3, "_V_") == 0) {
                const size_t sm = id.find("_SM_");
                if (sm != std::string::npos && id.find_first_not_of("0123456789_", sm + 4) == std::string::npos) id.resize(sm + 4);
            }
            o += std::to_string(id.size()) + id;
            prev_ident = true;
            continue;
        }
        if (c == 'T' && i + 1 < n.size() && (n[i + 1] == '_' || isdigit((unsigned char) n[i + 1]))) {   // a template parameter, not a length
            const size_t e = n.find('_', i);
            if (e == std::string::npos) break;
            o += n.substr(i, e + 1 - i);
            i = e + 1;
            continue;
        }
        if (c == 'S' && i + 1 < n.size() && (n[i + 1] == '_' || isdigit((unsigned char) n[i + 1]) || isupper((unsigned char) n[i + 1]))) {
            size_t e = i + 1;
            while (e < n.size() && (isdigit((unsigned char) n[e]) || isupper((unsigned char) n[e]))) e++;
            if (e < n.size() && n[e] == '_') {
                if (!(i >= 1 && n[i - 1] == 'N')) o += "S_";
                i = e + 1;
                continue;
            }
        }
        if (c == 'N' || c == 'E' || c == 'L') {
            i++;
            continue;
        }
        o += lm(c);
        i++;
    }
    return o;
}

// the source file that holds every kernel of one .cu file: srcs, per kernel, the sources the index names for it (nullptr: not in the index). A kernel without a
// source is left out of the choice: one no file has, or one only a single card type's folder has (the index then names "<folder>/<source>" alone: mmq.cuh's JIWZ
// order for GB10). The second kind emptied the choice: with the release's kernels for all card types every MMQ file ran the embedded compute_75 PTX, on a 580
// driver "unsupported toolchain" and the end of the process (2026-12-22). absent: the kernels left out. "": no source holds the others
static inline std::string ggml_kf_common_source(const std::vector<const std::vector<std::string> *> & srcs, int & absent) {
    std::vector<std::string> common;
    bool first = true;
    for (const auto * s : srcs) {
        if (!s || s->empty()) { ++absent; continue; }
        if (first) { common = *s; first = false; continue; }
        std::vector<std::string> keep;
        for (const std::string & c : common) { if (std::find(s->begin(), s->end(), c) != s->end()) { keep.push_back(c); } }
        common.swap(keep);
        if (common.empty()) { return ""; }
    }
    return common.empty() ? "" : common[0];
}

// the architecture folder whose cubins run on a card of compute capability major.minor: an arch-specific folder (sm120a) only on its exact
// capability, a plain one (sm86) on any card of its major with an equal or higher minor (SASS runs forward within a major); the closest wins, "" for none
static inline std::string pick_arch_folder(const std::vector<std::string> & folders, int major, int minor) {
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

// the device code stamp a kernel folder was compiled for (its file "rev", scripts/kernel-files.py), "" when it has none
static inline std::string ggml_kf_folder_rev(const std::string & folder) {
    std::ifstream f(folder + "/rev");
    std::string   rev;
    f >> rev;
    return rev;
}
