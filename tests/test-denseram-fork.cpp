// which weights of a model without experts the loader leaves to the RAM pool (src/llama-denseram-fork.h), no GPU
#include "../src/llama-denseram-fork.h"
#include <cstdio>

static int fails = 0;
static void eq(const char * what, bool got, bool want) { if (got != want) { fprintf(stderr, "FAIL %s\n", what); ++fails; } }

int main() {
    (void) g_dense_ram;
    eq("a weight that stays in RAM",              dense_ram_takes_fork(true,  false, true,  false), true);
    eq("a weight on a card",                      dense_ram_takes_fork(false, false, true,  false), false);
    eq("a table read by rows keeps its own path", dense_ram_takes_fork(true,  true,  true,  false), false);
    eq("a weight the loader converts",            dense_ram_takes_fork(true,  false, false, false), false);
    eq("a dry load only measures",                dense_ram_takes_fork(true,  false, true,  true),  false);
    if (fails) { fprintf(stderr, "%d FAILED\n", fails); return 1; }
    printf("test-denseram-fork: 0 FAILED\n");
    return 0;
}
