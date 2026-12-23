// Unit test of the decode call's answer to a CUDA out-of-memory (src/llama-oomretry-fork.h oom_take_back_fork). No GPU, no model.
// -DOOMRETRY_TEST_OLD runs the checks on the rule before: it must fail the kernel-load guard's case.
// build: cmake --build <dir> --target test-oomretry-fork;  run: ctest -R test-oomretry-fork
#include "../src/llama-oomretry-fork.h"
#include "../ggml/src/ggml-cuda/load-guard-fork.h"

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
#ifndef OOMRETRY_TEST_OLD
    CHECK(!oom_shrinks_pass_fork(true, false, true,  true));    // Qwen3.6 157-token call: a guard trip with the room at its most keeps the pass size
    CHECK( oom_shrinks_pass_fork(true, false, false, true));    // CUDA's own memory really ran out: smaller passes
    CHECK(!oom_shrinks_pass_fork(true, true,  false, true));    // the room grew: the same pass again
    CHECK(!oom_shrinks_pass_fork(true, false, false, false));   // the smallest pass cannot shrink
#endif
    const size_t M = (size_t) 1 << 20;
    CHECK( ggml_cuda_load_guard_trips(14 * M, 16 * M, 0, 0));    // under the room, nothing of the call ran: stop it, it goes back as never run
    CHECK(!ggml_cuda_load_guard_trips(14 * M, 16 * M, 0, 5));    // Inkling W10 4-token call: splits ran already, stopping it failed the call (HTTP 500)
    CHECK(!ggml_cuda_load_guard_trips(14 * M, 16 * M, 4, 0));    // the fourth trip in a row lets the graph through
    CHECK(!ggml_cuda_load_guard_trips(64 * M, 16 * M, 0, 0));    // room enough
    CHECK(ggml_cuda_graph_drop_pick(40 * M, 32 * M, { 5, 3, 9 }) == -1);    // enough free: every recorded graph stays
    CHECK(ggml_cuda_graph_drop_pick(20 * M, 32 * M, { 5, 3, 9 }) == 1);     // short: the longest unused goes
    CHECK(ggml_cuda_graph_drop_pick(20 * M, 32 * M, { 5, -1, 9 }) == 0);    // the running one and those in use are not dropped
    CHECK(ggml_cuda_graph_drop_pick(20 * M, 32 * M, { -1, -1 }) == -1);     // none left: the guard decides
    CHECK(ggml_cuda_graph_drop_pick(0, 32 * M, {}) == -1);
    CHECK( ggml_cuda_graph_may_record(200 * M, 64 * M, 0));
    CHECK(!ggml_cuda_graph_may_record(1 * M, 64 * M, 1));       // Inkling with its draft: one dropped, 1 MiB free before and after, recorded all the same until nothing fit
    CHECK( ggml_cuda_graph_may_record(60 * M, 64 * M, 1));      // in the place of a dropped one
    CHECK(!ggml_cuda_graph_may_record(60 * M, 64 * M, 0));
    CHECK(!ggml_cuda_graph_may_record(47 * M, 64 * M, 9));      // never into the last three quarters
    // GLM 5.3's draft on 8 GB: 2048 rows at positions 1134 to 3181 ran out of memory, a share of their tokens x cells is the ceiling
    const uint64_t tc = 4798687 < 2048ull * 3182 ? 4798687 : 0;
    CHECK(oom_pass_cells_fork(0, 2048, 3181) == 3182 && oom_pass_cells_fork(3182, 4, 3185) == 3186);
    CHECK(oom_pass_cap_fork(tc, 2048, 32, 2048) == 2048);                               // the old count: the same pass again
    CHECK(oom_pass_cap_fork(tc, oom_pass_cells_fork(0, 2048, 3181), 32, 2048) == 1504);
    CHECK(oom_pass_cap_fork(100, 3182, 32, 2048) == 32);                                // never below the smallest pass
    if (g_fail) { fprintf(stderr, "test-oomretry-fork: %d failed\n", g_fail); return 1; }
    printf("test-oomretry-fork: ok\n");
    return 0;
}
