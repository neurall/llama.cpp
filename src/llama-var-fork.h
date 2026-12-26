#pragma once
// fork: every variable by its name, for the token debugger (GET /moe/debug?get=NAME, POST {"set": "NAME=VALUE"}) and for gdb on a stopped server:
//   (gdb) call (const char *) llama_var_get("g_pipe_us")      (gdb) call (int) llama_var_set("g_pipe_step", "256")
// A file makes its own variables known with LLAMA_VAR(name) once, where they are defined. Numbers, bools and lists of numbers ("1;2;3").
// A plain variable is written without a lock: set it only while the server waits at a stop.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

static inline std::string llama_var_text(double v) { char b[32]; snprintf(b, sizeof b, "%.10g", v); return b; }
template <class T> std::enable_if_t<std::is_arithmetic_v<T>, std::string> llama_var_text_of(const T & v) { return llama_var_text((double) v); }
template <class T> std::string llama_var_text_of(const std::vector<T> & v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) { s += (i ? ";" : "") + llama_var_text((double) v[i]); }
    return s;
}
static inline bool llama_var_number(const std::string & s, double & v) { char * e = nullptr; v = strtod(s.c_str(), &e); return !s.empty() && *e == 0; }
template <class T> std::enable_if_t<std::is_arithmetic_v<T>, bool> llama_var_parse(const std::string & s, T & v) {
    double d;
    if (!llama_var_number(s, d) || (std::is_unsigned_v<T> && d < 0.0)) { return false; }   // the variable keeps its value
    v = (T) d;
    return true;
}
template <class T> bool llama_var_parse(const std::string & s, std::vector<T> & v) {
    std::vector<T> n;
    for (size_t i = 0; i < s.size(); ) {
        const size_t j = std::min(s.find(';', i), s.size());
        T x;
        if (!llama_var_parse(s.substr(i, j - i), x)) { return false; }
        n.push_back(x);
        i = j + 1;
    }
    v = n;
    return true;
}

// llama-moestate-fork.cpp
bool llama_var_add_fork(const char * name, std::function<std::string()> get, std::function<bool(const std::string &)> set);
#define LLAMA_VAR(x) static const bool llama_var_known_##x = llama_var_add_fork(#x, [] { return llama_var_text_of(x); }, [](const std::string & s) { return llama_var_parse(s, x); })
