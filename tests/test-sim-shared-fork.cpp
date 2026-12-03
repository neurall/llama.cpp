// Unit test of the shared sim rule (ggml/src/ggml-sim-fork.h): several simulated machines on one, each sees only its own use. No GPU.
// build: cmake --build <dir> --target test-sim-shared-fork;  run: ctest -R test-sim-shared-fork
#include "../ggml/src/ggml-sim-fork.h"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    const size_t G = (size_t) 1 << 30;
    // the plain sim's rule (gap fixed at the first reading): slot 1 of 3 on a 23.5 GiB card, keep 6.9; slots 2 and 3 then take 7.4 each
    const size_t real0 = 23 * G + G / 2, keep = 6 * G + 9 * G / 10, gap = real0 - keep;
    const size_t real_after = real0 - 2 * (7 * G + 4 * G / 10);   // slot 1 itself has used nothing yet
    const size_t plain = real_after > gap ? real_after - gap : 0;
    CHECK(plain == 0);   // the bug: slot 1's simulated card looks full
    // shared rule: slot 1 still has its own 6.9 GiB
    CHECK(ggml_sim_shared_free_fork(keep, G, G, real_after) == keep);
    // its own use counts
    CHECK(ggml_sim_shared_free_fork(keep, G, G + 2 * G, real_after) == keep - 2 * G);
    // past what it was given: 0
    CHECK(ggml_sim_shared_free_fork(keep, 0, keep + G, real_after) == 0);
    // never more than the real free memory
    CHECK(ggml_sim_shared_free_fork(keep, 0, 0, G) == G);
    // own memory shrank below the first reading: still only what was given
    CHECK(ggml_sim_shared_free_fork(keep, 2 * G, G, real0) == keep);
    // RSS reader: this process is resident
#if defined(__linux__)
    CHECK(ggml_sim_own_rss_fork() > 0);
#endif
    if (g_fail) { fprintf(stderr, "test-sim-shared-fork: %d failed\n", g_fail); return 1; }
    printf("test-sim-shared-fork: ok\n");
    return 0;
}
