#pragma once
// fork: a prompt pass that takes the slow kernel of an op that has a fast one says so, once a card, op and reason (user 2026-12-26: "check all models if they fall back to slow
// kernels, log it more visibly"). GLM 5.3's recurrent layers ran token by token and its sparse index by the vector kernel for weeks, with no word in any log.
// Pure but for the log line; tests/test-slowkernel-fork.cpp

#include <cstdint>
#include <mutex>
#include <set>
#include <string>

// tokens: of the pass. fast_here: this card has the fast kernel of this op. A decode call or a draft's few rows are no fault: the fast kernels are made for passes
static inline bool slow_kernel_fork(int64_t tokens, bool fast_here, bool took_fast) { return tokens >= 64 && fast_here && !took_fast; }

// the line to print, empty: said before
static inline std::string slow_kernel_line_fork(int device, const char * op, const std::string & why, int64_t tokens) {
    static std::mutex mu;
    static std::set<std::string> said;
    const std::string key = std::to_string(device) + op + why;
    std::lock_guard<std::mutex> lock(mu);
    if (!said.insert(key).second) { return ""; }
    return "SLOW KERNEL: CUDA" + std::to_string(device) + ": " + op + ", a pass of " + std::to_string(tokens) + " tokens: " + why + "\n";
}
