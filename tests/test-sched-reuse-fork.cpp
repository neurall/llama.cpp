// fork: src/llama-schedreuse-fork.h, when a re-reserve keeps the scheduler (and its pinned compute buffers)
#include "../src/llama-schedreuse-fork.h"
#include <cstdio>
#include <cstdlib>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

int main() {
    // the Glimmer case: same shape at the first request's reserve: kept (the old rule always made a new one)
    CHECK(sched_reusable(true, true, true, true, true, 65536, 65536));
    CHECK(sched_reusable(true, false, false, true, true, 65536, 32768));
    // no scheduler yet: a new one
    CHECK(!sched_reusable(false, true, true, true, true, 0, 65536));
    // pipeline parallelism switched (copies change): a new one
    CHECK(!sched_reusable(true, true, false, true, true, 65536, 65536));
    CHECK(!sched_reusable(true, false, true, true, true, 65536, 65536));
    // op offload switched: a new one
    CHECK(!sched_reusable(true, true, true, true, false, 65536, 65536));
    // a larger graph than the hash set holds: a new one
    CHECK(!sched_reusable(true, true, true, true, true, 65536, 65537));
    printf("test-sched-reuse-fork: ok\n");
    return 0;
}
