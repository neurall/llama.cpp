// Unit test of the host room rule (src/llama-hostroom-fork.h). No GPU, no model.
// build: cmake --build <dir> --target test-hostroom-fork;  run: ctest -R test-hostroom-fork
#include "../src/llama-hostroom-fork.h"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    {   // W10 without page file, Qwen3.8 12-05: the dGPU's free VRAM comes off the commit side (WDDM commits it later)
        const size_t G = (size_t) 1 << 30;
        const size_t r = host_room_equiv_calc(24 * G, 13 * G, SIZE_MAX, 7 * G);
        if (r != 13 * G + HOST_COMMIT_MARGIN_BACK - 7 * G) { printf("FAIL room: free VRAM off the commit (%zu)\n", r); return 1; }
        // the pin loop stops at room < 1 GiB piece + 4 GiB floor: commit left at its end covers the VRAM
        size_t c = 21 * G; while (host_room_equiv_calc(24 * G, c, SIZE_MAX, 7 * G) >= 5 * G) { c -= G; }
        if (c < 7 * G) { printf("FAIL room: pin leaves %zu GiB commit for 7 GiB of VRAM\n", c / G); return 1; }
        if (host_room_equiv_calc(24 * G, 13 * G, SIZE_MAX) != host_room_equiv_calc(24 * G, 13 * G, SIZE_MAX, 0)) { printf("FAIL room: default dev 0\n"); return 1; }
    }
    const double GiB = 1073741824.0;
    const auto gib = [&](double g) { return (size_t) (g * GiB); };
    // W10 2026-11-26 (RTX 4060 8 GB, Inkling 2 Mini 14.7 GiB): 22.2 GiB RAM free, 21.8 GiB of commit left (25.5 of 47.3 in use, the page file unable to grow),
    // 6.9 GiB of free VRAM. Free RAM alone pinned all 14.7 GiB (14.7 + the 4.4 GiB margin < 22.2) and left 6.3 GiB of commit for the 3.3 GiB KV arena, the
    // graphs and CUDA: "bad allocation" at the first decode. With the devices' commit taken off, the room no longer holds the whole model pinned.
    const size_t room = host_room_fork_calc(gib(22.2), gib(21.8), SIZE_MAX, gib(6.9));
    CHECK(room > gib(14.8) && room < gib(15.0));
    const size_t margin = gib(4.4), model = gib(14.7);
    CHECK(model + margin > room);              // not pinned whole: the rest goes to the RAM pool / mapping
    CHECK(room - margin < model);              // the pin budget (room less the margin) is below the model
    CHECK(gib(21.8) - (room - margin) > gib(6.9));   // the commit left after the pin holds what the devices still take
    // free RAM alone, the old reading: the whole model pinned
    CHECK(host_room_fork_calc(gib(22.2), SIZE_MAX, SIZE_MAX) == gib(22.2));
    // a job's limit is a ceiling as well, and the devices' share comes off it too
    CHECK(host_room_fork_calc(gib(22.2), gib(21.8), gib(10.0), gib(2.0)) == gib(8.0));
    // no device term and plenty of commit: free RAM rules (Linux readers never pass a commit)
    CHECK(host_room_fork_calc(gib(5.0), gib(40.0), SIZE_MAX) == gib(5.0));
    // the budget beside a margin: the margin off the free RAM only. W10 without a page file 12-05: 13 GiB RAM free, 5 GiB commit left after our pins: the old
    // rule (min - 4 GiB) gave 1 GiB, the pass budget's floor (passes of 1280, prompt 250 i/s); the commit keeps a 0.5 GiB reserve: 4.5 GiB
    CHECK(host_budget_calc(gib(13.0), gib(5.0), SIZE_MAX, gib(4.0), gib(0.5)) == gib(4.5));
    CHECK(std::min(gib(13.0), gib(5.0)) - gib(4.0) == gib(1.0));   // the old rule, for the record
    CHECK(host_budget_calc(gib(5.0), gib(40.0), SIZE_MAX, gib(4.0), gib(0.5)) == gib(1.0));   // RAM short: the margin binds
    CHECK(host_budget_calc(gib(3.0), gib(40.0), SIZE_MAX, gib(4.0), gib(0.5)) == 0);          // never below 0
    CHECK(host_budget_calc(gib(30.0), SIZE_MAX, SIZE_MAX, gib(4.0), gib(0.5)) == gib(26.0));  // no commit reading (Linux): RAM less margin
    // the reading in MemAvailable terms: W10 12-05 after the pool fill, 13 GiB RAM free, 2.58 GiB commit left: old reading 2.58 (< floor 4: the pool gave back
    // 2.1 GiB); new 6.08, the floor leaves the pool; RAM short still binds; no commit reading: RAM
    CHECK(host_room_equiv_calc(gib(13.0), gib(2.58), SIZE_MAX) == gib(2.58) + HOST_COMMIT_MARGIN_BACK);
    CHECK(host_room_equiv_calc(gib(3.0), gib(20.0), SIZE_MAX) == gib(3.0));
    CHECK(host_room_equiv_calc(gib(13.0), SIZE_MAX, SIZE_MAX) == gib(13.0));
    // devices that take more than the commit left: no room, never a wrapped huge number
    CHECK(host_room_fork_calc(gib(22.2), gib(3.0), SIZE_MAX, gib(6.9)) == 0);
    CHECK(host_room_fork_calc(gib(22.2), gib(21.8), gib(1.0), gib(6.9)) == 0);
    // the page file's growth: W10 after space came back (16 of 32 GiB, 112 GB free on N:): 16 GiB more commit, the whole model pinned again
    CHECK(host_pagefile_growth_fork_calc(gib(16), gib(32), gib(112), gib(4)) == gib(16));
    CHECK(host_room_fork_calc(gib(22.1), gib(19.7) + gib(16), SIZE_MAX, gib(6.9)) == gib(22.1));
    // a full drive (124 KB free, the 18:15 crash): no growth, the commit left is all there is
    CHECK(host_pagefile_growth_fork_calc(gib(16), gib(32), 126976, gib(4)) == 0);
    // a drive with less room than the maximum: only what it holds beyond the reserve; a file already at its maximum: none
    CHECK(host_pagefile_growth_fork_calc(gib(16), gib(32), gib(10), gib(4)) == gib(6));
    CHECK(host_pagefile_growth_fork_calc(gib(32), gib(32), gib(100), gib(4)) == 0);
    if (g_fail) { fprintf(stderr, "test-hostroom-fork: %d failed\n", g_fail); return 1; }
    printf("test-hostroom-fork: ok\n");
    return 0;
}
