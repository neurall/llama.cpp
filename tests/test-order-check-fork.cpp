// Unit tests of the order check (ggml/src/ggml-order-check-fork.h): it names two queues that use the same bytes with no fence between them, without any timing. No GPU.
#include "../ggml/src/ggml-order-check-fork.h"

#include <cstdio>

static int g_fail = 0;
static void check(const char * what, bool ok) { if (!ok) { printf("FAIL %s\n", what); g_fail++; } }

int main() {
    int m = 0, up = 0, third = 0, e1 = 0, e2 = 0;
    const void * M = &m, * U = &up, * T = &third;   // the compute queue, an upload queue, one more
    {
        order_check o;
        check("the first use", !o.touch(M, 0, 100, true, "graph"));
        order_check::access old;
        check("an upload over bytes the graph may still use", o.touch(U, 50, 150, true, "upload", &old) && old.who == "graph" && old.q == M);
        check("beside them", !o.touch(U, 200, 300, true, "upload"));
        check("the same queue again", !o.touch(U, 200, 300, true, "upload"));
        check("two reads", !o.touch(M, 400, 500, false, "a") && !o.touch(U, 400, 500, false, "b"));
        check("a write over both", o.touch(T, 400, 500, true, "c"));
    }
    {
        order_check o;
        o.touch(M, 0, 100, true, "graph 1");
        o.record(&e1, M);
        o.touch(M, 100, 200, true, "graph 2");
        o.wait(U, &e1);
        check("behind the fence", !o.touch(U, 0, 100, true, "upload"));
        check("the fence was recorded before graph 2", o.touch(U, 100, 200, true, "upload"));
        o.record(&e2, U);
        check("the reader without the upload's fence", o.touch(M, 0, 100, false, "graph 3"));
        o.wait(M, &e2);
        check("the reader behind it", !o.touch(M, 0, 100, false, "graph 3"));
    }
    {   // what a queue waited for goes on to who waits for it, and through the host
        order_check o;
        o.touch(M, 0, 100, true, "graph");
        o.record(&e1, M); o.wait(U, &e1); o.record(&e2, U);
        o.wait(T, &e2);
        check("through a second queue", !o.touch(T, 0, 100, true, "x"));
        o.touch(M, 200, 300, true, "graph");
        check("the host reads too early", o.touch(nullptr, 200, 300, false, "host"));
        o.touch(M, 300, 400, true, "graph");
        o.join(nullptr, M);
        check("the host drained the queue", !o.touch(nullptr, 300, 400, true, "host"));
        check("work queued after that knows it", !o.touch(U, 300, 400, true, "upload"));
    }
    {   // the parts that stick out of a replaced range stay known; memory that went back is forgotten
        order_check o;
        o.touch(M, 0, 300, true, "graph");
        o.touch(M, 100, 200, true, "graph 2");
        check("left", o.touch(U, 0, 50, true, "u")); check("right", o.touch(U, 250, 300, true, "u"));
        o.forget(0, 300);
        check("freed", !o.touch(T, 0, 300, true, "new owner"));
    }
    printf(g_fail ? "%d failed\n" : "order check: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
