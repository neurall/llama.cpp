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
    CHECK(!ggml_cuda_load_guard_trips(14 * M, 16 * M, 0, 5));    // Inkling the 8 GB laptop 4-token call: splits ran already, stopping it failed the call (HTTP 500)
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
    {   // refused recordings and CUDA's room (ERNIE 5.5 on 8 GB: 63 MiB free after the room's give-back, no graph recorded, 131072 runs refused)
        const int64_t busy = GGML_CUDA_GRAPH_BUSY_US, t0 = 5 * busy;
        CHECK(!ggml_cuda_graph_may_record(63 * M, 64 * M, 0));                      // the state: nothing is recorded, nothing can be dropped
        CHECK(ggml_cuda_graph_short_since(0, 0, t0) == t0);                         // the first refusal starts the run
        CHECK(ggml_cuda_graph_short_since(t0, t0 + busy / 3, t0 + busy / 2) == t0); // the next token's refusals belong to it
        CHECK(ggml_cuda_graph_short_since(t0, t0 + busy / 3, t0 + 3 * busy) == t0 + 3 * busy);   // refusals after a gap (another request): a new run
        CHECK(ggml_cuda_graph_short_since(0, t0 + busy / 3, t0 + busy / 2) == t0 + busy / 2);    // a recording ended the run: the next refusal starts one
        CHECK(!ggml_cuda_graph_asks_room(busy / 2, 0));     // refused for less than a graph stays in use: an idle graph's place may still come
        CHECK( ggml_cuda_graph_asks_room(busy, 0));         // no recorded graph and none came: the room is asked (the old rule never asked)
        CHECK(!ggml_cuda_graph_asks_room(60 * busy, 468));  // recorded graphs in turn (a draft's graphs of every length): the rest runs unrecorded, no room taken
        // Inkling 2 Mini with copying on: the pause between two requests on a card that is short keeps the recordings, nothing has to be recorded again
        CHECK(!ggml_cuda_graph_idle_goes(13 * busy, true, true));
        CHECK( ggml_cuda_graph_idle_goes(13 * busy, true, false));   // room enough: as upstream
        CHECK( ggml_cuda_graph_idle_goes(13 * busy, false, true));   // no recording: only host memory, it goes
        CHECK(!ggml_cuda_graph_idle_goes(9 * busy, true, false));
        // a request after a pause: the 10 s sweep destroyed every recording, their memory is CUDA's still
        CHECK( ggml_cuda_graph_has_place(0, 2340, 5));       // the new graph takes a place: no drop, no lend
        CHECK( ggml_cuda_graph_may_record(63 * M, 64 * M, ggml_cuda_graph_has_place(0, 2340, 5)));   // ... and is recorded under the kept bytes (refused before: nothing to drop)
        CHECK(!ggml_cuda_graph_has_place(2340, 2340, 5));    // every place is a graph in turn
        CHECK(!ggml_cuda_graph_has_place(0, 0, 5));          // nothing was ever recorded: no place (the first ones get their memory from the room)
        CHECK( ggml_cuda_graph_has_place(2340, 2340, 0));    // a graph that records nothing needs no drop
    }
    // GLM 5.3's draft on 8 GB: 2048 rows at positions 1134 to 3181 ran out of memory, a share of their tokens x cells is the ceiling
    const uint64_t tc = 4798687 < 2048ull * 3182 ? 4798687 : 0;
    CHECK(oom_pass_cells_fork(0, 2048, 3181) == 3182 && oom_pass_cells_fork(3182, 4, 3185) == 3186);
    CHECK(oom_pass_cap_fork(tc, 2048, 32, 2048) == 2048);                               // the old count: the same pass again
    CHECK(oom_pass_cap_fork(tc, oom_pass_cells_fork(0, 2048, 3181), 32, 2048) == 1504);
    CHECK(oom_pass_cap_fork(100, 3182, 32, 2048) == 32);                                // never below the smallest pass
    CHECK(oom_ceiling_at_request_fork(tc, false) == 0);                                 // a new request starts without the limit an earlier one met
    CHECK(oom_ceiling_at_request_fork(tc, true) == tc);                                 // CUDA's own memory with its room at the most: it holds
    if (g_fail) { fprintf(stderr, "test-oomretry-fork: %d failed\n", g_fail); return 1; }
    printf("test-oomretry-fork: ok\n");
    return 0;
}
