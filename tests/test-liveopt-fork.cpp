// fork: a switch read once is read again after a live change, and only then (llama-liveopt-fork.h)
#include "../src/llama-liveopt-fork.h"
#include <cstdio>
std::atomic<uint32_t> g_llama_opt_changes { 0 };
static int g_value = 1, g_reads = 0;
static int a() { const int v = llama_live_opt([]() -> int { g_reads++; return g_value; }); return v; }
static int b() { const int v = llama_live_opt([]() -> int { return g_value * 10; }); return v; }
int main() {
    int bad = 0;
    const auto check = [&](const char * what, bool ok) { printf("%s  %s\n", ok ? "OK  " : "FAIL", what); bad += !ok; };
    check("first use reads", a() == 1 && b() == 10);
    g_value = 2;
    check("no change announced: the first value stays, one read", a() == 1 && g_reads == 1);
    g_llama_opt_changes++;
    check("after a change every place reads again", a() == 2 && b() == 20);
    a(); a();
    check("and only once", g_reads == 2);
    return bad;
}
