// fork: the attention type of a position (ppx_phase, src/llama-passplan-fork.h), by which the planner module decides, and the module interface's lookups
// (src/llama-planmod-fork.h). No GPU, no model.
#include "../src/llama-passplan-fork.h"
#include "../src/llama-planmod-fork.h"

#include <cstdio>
#include <cstring>

static int g_bad = 0;
static void check(bool ok, const char * what) { if (!ok) { g_bad++; printf("FAILED: %s\n", what); } }

int main() {
    // us_cell is the layers of a kind
    const auto is = [](const char * a, const char * b) { return strcmp(a, b) == 0; };
    check(is(ppx_phase(nullptr, 0, 5000), "recurrent"), "no layer attends");
    ppx_att_kind full;  full.us_cell = 65;
    check(is(ppx_phase(&full, 1, 0), "full") && is(ppx_phase(&full, 1, 1e6), "full"), "every layer sees the whole context: full from the first token to the last");
    ppx_att_kind win;   win.us_cell = 40; win.until = 1024; win.block = 1e18;
    check(is(ppx_phase(&win, 1, 0), "full") && is(ppx_phase(&win, 1, 1023), "full"), "a window that is not full yet grows like full attention");
    check(is(ppx_phase(&win, 1, 1024), "window") && is(ppx_phase(&win, 1, 1e6), "window"), "a full window: flat");
    ppx_att_kind spr;   spr.us_cell = 40; spr.until = 2048;
    check(is(ppx_phase(&spr, 1, 2047), "full") && is(ppx_phase(&spr, 1, 2048), "sparse"), "a sparse selection behind its gate");
    ppx_att_kind mix[2];   // 10 layers see everything, 50 a window of 1024 cells: the window weighs more until the 10 layers read 5 x its cells
    mix[0].us_cell = 10;
    mix[1].us_cell = 50; mix[1].until = 1024; mix[1].block = 128;
    check(is(ppx_phase(mix, 2, 512), "full") && is(ppx_phase(mix, 2, 2048), "window") && is(ppx_phase(mix, 2, 5119), "window") && is(ppx_phase(mix, 2, 5120), "full"),
          "full, window, full again: the type follows what most of a token's attention reads");
    ppx_att_kind ws[2] = { win, spr };   // 40 layers with a window of 1024 cells, 40 with a sparse gate at 2048
    check(is(ppx_phase(ws, 2, 1500), "full"), "the window is full but the sparse layers still grow and read more");
    check(is(ppx_phase(ws, 2, 4096), "sparse"), "both flat: the sparse layers read 2048 cells, the window layers 1024");
    ws[0].us_cell = 100;
    check(is(ppx_phase(ws, 2, 4096), "window"), "100 window layers read more than 40 sparse ones: the larger flat part names the type");

    const char * names[] = { "cells", "vram_hit" };
    const double vals[]  = { 4096.0, 0.25 };
    planner_io io = {};
    io.version = 1; io.phase = "window"; io.n_vars = 2; io.names = names; io.values = vals;
    check(planmod_var(&io, "vram_hit", -1.0) == 0.25 && planmod_var(&io, "cells", -1.0) == 4096.0, "a watched number by its name");
    check(planmod_var(&io, "ssd_gbs", -1.0) == -1.0, "a number the engine never measured: the caller's value");
    check(planmod_phase(&io, "window") && !planmod_phase(&io, "full"), "the attention type by its name");

    if (g_bad) { printf("%d checks failed\n", g_bad); return 1; }
    printf("planner module rules: all checks passed\n");
    return 0;
}
