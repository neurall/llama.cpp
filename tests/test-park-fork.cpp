// target park start rule (src/llama-park-fork.h), bug-log 24/32: no shape of a run without a draft may start the park
#include "../src/llama-park-fork.h"
#include <cstdio>
#include <initializer_list>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    const int bell = 16;
    // no speculative decoder: never, whatever the call (prompt pass, 1-token decode, 2- and 4-token chain calls with every row out, 2 sequences)
    for (int n : { 1, 2, 4, 16, 1963, 7008 }) {
        for (int o : { 0, 1, n }) { CHECK(!tgt_park_runs(false, false, n, o, bell)); }
    }
    // speculative decoder on: prompt passes and single-token decode keep the context's scheduler
    CHECK(!tgt_park_runs(false, true, 1963, 1, bell));
    CHECK(!tgt_park_runs(false, true, 1963, 1963, bell));   // a pass larger than the bell runs, every row out (embeddings)
    CHECK(!tgt_park_runs(false, true, 1, 1, bell));
    CHECK(!tgt_park_runs(false, true, 4, 1, bell));         // a chain call with one row out
    // a verify call starts it, and it stays
    CHECK(tgt_park_runs(false, true, 3, 3, bell));
    CHECK(tgt_park_runs(true, true, 1, 1, bell));
    CHECK(tgt_park_runs(true, true, 1963, 1, bell));
    // a request that does not draft after one that did: no park, whatever the call
    for (int n : { 1, 2, 4, 1963 }) { CHECK(!tgt_park_runs(true, false, n, n, bell)); CHECK(!tgt_park_runs(true, false, n, 1, bell)); }
    // one slot per kind of call: a single token with and without undo rows never shares one (each change built the graph again), and no two calls meet by accident
    CHECK(tgt_park_key(1, bell, 1, true) != tgt_park_key(1, bell, 1, false));
    CHECK(tgt_park_key(1, bell, 1, true) == tgt_park_key(1, bell, 1, true));
    CHECK(tgt_park_key(1963, bell, 0, true) == 0 && tgt_park_key(1963, bell, 0, false) == 0);   // a prompt's passes stay on the context's own scheduler
    CHECK(tgt_park_key(2, bell, 1, true) % TGT_PARK_PLAIN == tgt_park_key(2, bell, 1, false));   // the log line's size
    for (int a = 1; a <= bell; a++) { for (int b = 1; b <= bell; b++) { CHECK(tgt_park_key(a, bell, 1, true) != tgt_park_key(b, bell, 1, false)); } }
    if (g_fail == 0) { printf("test-park-fork: all passed\n"); }
    return g_fail == 0 ? 0 : 1;
}
