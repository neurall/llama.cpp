// fork: src/llama-schedreuse-fork.h, when a re-reserve keeps the scheduler (and its pinned compute buffers)
#include "../src/llama-schedreuse-fork.h"
#include <cstdio>
#include <cstdlib>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

int main() {
    // the Glimmer case: same shape at the first request's reserve: kept (the old rule always made a new one)
    CHECK(sched_reusable(true, true, true, true, true));
    CHECK(sched_reusable(true, false, false, true, true));
    // no scheduler yet: a new one
    CHECK(!sched_reusable(false, true, true, true, true));
    // pipeline parallelism switched (copies change): a new one
    CHECK(!sched_reusable(true, true, false, true, true));
    CHECK(!sched_reusable(true, false, true, true, true));
    // op offload switched: a new one
    CHECK(!sched_reusable(true, true, true, true, false));
    // a larger graph is not part of the rule (the scheduler grows itself): a re-reserve of a context whose compute buffers are shared with a draft
    // asked for more nodes and got a new scheduler, which aborted (Qwen3.8 DSpark, Qwen4 MTP with LLAMA_SHARE_COMPUTE_BUFFERS=1); the old rule took the
    // node counts and failed this case by its signature
    printf("test-sched-reuse-fork: ok\n");
    return 0;
}
