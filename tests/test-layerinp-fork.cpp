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
    if (fails) { fprintf(stderr, "%d FAILED\n", fails); return 1; }
    printf("test-layerinp-fork: 0 FAILED\n");
    return 0;
}
