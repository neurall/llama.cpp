// Unit test of the decode call's answer to a CUDA out-of-memory (src/llama-oomretry-fork.h oom_take_back_fork). No GPU, no model.
// -DOOMRETRY_TEST_OLD runs the checks on the rule before: it must fail the kernel-load guard's case.
// build: cmake --build <dir> --target test-oomretry-fork;  run: ctest -R test-oomretry-fork
#include "../src/llama-oomretry-fork.h"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

int main() {
#ifdef OOMRETRY_TEST_OLD
    auto back = [](bool inst, bool own, bool room, bool shrink, bool, bool splittable) { return inst ? (!own || room || shrink) : splittable; };
#else
    auto back = oom_take_back_fork;
#endif
    //         inst   own    room   shrink guard  splittable
    CHECK( back(true,  true,  false, false, true,  false));   // the guard stopped a 3-token call, the room at its most: run again (the guard lets it through)
    CHECK( back(true,  true,  true,  false, true,  false));   // the guard, the room grew: run again with the bigger room
    CHECK(!back(true,  true,  false, false, false, false));   // CUDA's own memory really ran out, no room, the smallest pass: an error
    CHECK( back(true,  true,  false, true,  false, true));    // ... a big pass: smaller passes
    CHECK( back(true,  false, false, false, false, false));   // a CUDA graph that did not fit: again without that CUDA graph
    CHECK( back(false, false, false, false, false, true));    // the pool could not grow, a pass above the smallest: smaller passes
    CHECK(!back(false, false, false, false, false, false));   // ... the smallest pass does not fit: an error
    if (g_fail) { fprintf(stderr, "test-oomretry-fork: %d failed\n", g_fail); return 1; }
    printf("test-oomretry-fork: ok\n");
    return 0;
}
