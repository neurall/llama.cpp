// fork: the token debugger on a waiting thread (src/llama-moestate-fork.cpp): the options of a request that also asks for a token pass hold for that pass.
// They were set behind it until 2026-12-26: a sweep with one request a value measured each value one late. No GPU.
#include "llama.h"   // needs the library: the commit gate builds only the tests that need headers alone

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>

extern "C" { const char * llama_var_get(const char * name); int llama_var_set(const char * name, const char * value); }
LLAMA_API void    llama_tokdbg_request_fork(void);
LLAMA_API int64_t llama_tokdbg_stop_fork(int64_t pos, int64_t left, int (*tokenpass)(void * ud, int32_t * tokens, int32_t repeat, int64_t * t0_us, double * ms, char * err, size_t err_n), void * ud);
LLAMA_API bool    llama_tokdbg_tokenpass_fork(const char * set, int32_t tokens, int32_t repeat, int64_t wait_s);
LLAMA_API bool    llama_tokdbg_ctl_fork(const char * set, int64_t at, int64_t in, bool go, int64_t wait_s);

static std::string seen;

int main() {
    llama_var_set("token-debug", "0");
    llama_tokdbg_request_fork();
    std::thread waits([] {
        llama_tokdbg_stop_fork(0, 10, [](void *, int32_t *, int32_t, int64_t * t0, double * ms, char *, size_t) {
            const char * v = llama_var_get("test-key");
            seen = v ? v : "none";
            t0[0] = 0; ms[0] = 1.0;
            return 1;
        }, nullptr);
    });
    bool ran = false;
    for (int i = 0; i < 500 && !ran; ++i) {   // until the thread waits at the stop
        ran = llama_tokdbg_tokenpass_fork("test-key=7", 1, 1, 5);
        if (!ran) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    }
    llama_tokdbg_ctl_fork(nullptr, INT64_MIN, 0, true, 0);
    waits.join();
    const bool ok = ran && seen == "7";
    printf(ok ? "token debugger, options before the token pass: passed\n" : "FAIL: the token pass %s, it saw test-key=%s, asked 7\n", ran ? "ran" : "did not run", seen.c_str());
    return ok ? 0 : 1;
}
