// the layer-input buffer's touched bytes (src/llama-layerinp-fork.h), no GPU
#include "../src/llama-layerinp-fork.h"
#include <cstdio>

static int fails = 0;
static void eq(const char * what, size_t got, size_t want) {
    if (got != want) { fprintf(stderr, "FAIL %s: got %zu want %zu\n", what, got, want); ++fails; }
}

int main() {
    const size_t row = 5120 * 3;   // DeepSeek-V4.1 + DSpark: 3 layers of 5120
    eq("dspark 16384 rows, ubatch 16384, last 129", llama_layer_inp_touched_floats_fork(row * 16384, 16384, 16384, 129), row * 129);
    eq("4 ubatches of 4096, last 129",              llama_layer_inp_touched_floats_fork(row * 16384, 16384, 4096, 129), row * 129 * 4);
    eq("last above the ubatch: whole ubatch",       llama_layer_inp_touched_floats_fork(row * 512, 512, 64, 100), row * 512);
    eq("last 0: every row",                         llama_layer_inp_touched_floats_fork(row * 512, 512, 512, 0), row * 512);
    eq("ubatch 0 taken as the batch",               llama_layer_inp_touched_floats_fork(row * 512, 512, 0, 8), row * 8);
    eq("ragged last ubatch counts",                 llama_layer_inp_touched_floats_fork(row * 1000, 1000, 300, 10), row * 40);
    eq("empty",                                     llama_layer_inp_touched_floats_fork(0, 512, 512, 8), 0);
    eq("an early pass stays on the card",     llama_layer_inp_pass_read_fork(true, 0, 512, 11264, 2048), 0);
    eq("the pass before the last 2048 rows",  llama_layer_inp_pass_read_fork(true, 8704, 512, 11264, 2048), 0);
    eq("the first pass with a row of them",   llama_layer_inp_pass_read_fork(true, 9216, 512, 11264, 2048), 1);
    eq("the last pass",                       llama_layer_inp_pass_read_fork(true, 10752, 512, 11264, 2048), 1);
    eq("a call shorter than the window",      llama_layer_inp_pass_read_fork(true, 0, 512, 1417, 2048), 1);
    eq("two sequences: every pass",           llama_layer_inp_pass_read_fork(false, 0, 512, 11264, 2048), 1);
    eq("no window: every pass",               llama_layer_inp_pass_read_fork(true, 0, 512, 11264, 0), 1);
    {   // the pinned slots of the pipeline's passes: a pass waits only for its slot's last user, the later write of the same rows stays, nothing is lost
        llama_layer_inp_slots_fork s;
        s.slot.resize(2);
        float pin[2] = { 0, 0 }, row[4] = { 0, 0, 0, 0 };
        size_t waits = 0;
        const auto wait = [&](size_t) { ++waits; };
        const size_t dst[4] = { 0, 1, 1, 2 };
        for (int pass = 0; pass < 4; ++pass) {
            const size_t i = s.take(wait);
            eq("slots in turn", i, (size_t) pass % 2);
            pin[i] = (float) (pass + 1);
            s.slot[i].push_back({ &pin[i], &row[dst[pass]], 1 });
            eq("waits only once the slots are used up", waits, (size_t) (pass < 2 ? 0 : pass - 1));
        }
        s.empty_all(wait);
        eq("row 0 from pass 1", (size_t) row[0], 1);
        eq("row 1 from pass 3, not pass 2", (size_t) row[1], 3);
        eq("row 2 from pass 4", (size_t) row[2], 4);
        s.empty_all(wait);
        eq("an empty slot waits for nothing", waits, 4);
        llama_layer_inp_slots_fork none;
        none.empty_all(wait);
        eq("no slots, no wait", waits, 4);
    }
    if (fails) { fprintf(stderr, "%d FAILED\n", fails); return 1; }
    printf("test-layerinp-fork: 0 FAILED\n");
    return 0;
}
