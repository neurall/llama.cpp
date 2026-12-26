#pragma once
// fork: a --moe switch read once and kept, until the token debugger or the planner module changes a setting: then it is read again at its next use (user 2026-12-26: "we need live
// token passes to work with changed params"). `const bool on = llama_live_opt([] { ... });` in place of `static const bool on = [] { ... }();`: each lambda is a type of its own, so
// each place keeps its own value. A server nobody changes reads each switch once, as before
#include <atomic>
#include <cstdint>

extern std::atomic<uint32_t> g_llama_opt_changes;   // llama-moestate-fork.cpp: raised by llama_var_set and by a planner module's new values

template <class F> static inline auto llama_live_opt(F read) {
    static std::atomic<uint32_t>         seen { g_llama_opt_changes.load() };   // before the value: a change in between is seen at the next use
    static std::atomic<decltype(read())> value { read() };
    const uint32_t now = g_llama_opt_changes.load(std::memory_order_relaxed);
    if (seen.load(std::memory_order_acquire) != now) {
        value.store(read());
        seen.store(now, std::memory_order_release);
    }
    return value.load(std::memory_order_relaxed);
}
