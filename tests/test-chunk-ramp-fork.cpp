// Unit test of the CUDA graph chunk ramp (ggml/src/ggml-cuda/chunk-ramp-fork.h). No GPU.
// build: cmake --build <dir> --target test-chunk-ramp-fork;  run: ctest -R test-chunk-ramp-fork
#include "../ggml/src/ggml-cuda/chunk-ramp-fork.h"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    const ggml_cuda_ramp_cost c = ggml_cuda_ramp_cost_default();
    // the ramp doubles up to the chunk size and stays there; no chunking stays none
    CHECK(ggml_cuda_ramp_len(0, 128, 512) == 128 && ggml_cuda_ramp_len(1, 128, 512) == 128 && ggml_cuda_ramp_len(2, 128, 512) == 256 && ggml_cuda_ramp_len(3, 128, 512) == 512 && ggml_cuda_ramp_len(9, 128, 512) == 512);
    // the ramp's chunks add up to whole chunks: every later chunk starts at a multiple of chunk_size, as without the ramp (the stream plan is per chunk)
    for (int f = 16; f <= 512; f *= 2) {
        int at = 0, k = 0;
        while (at < 512) { at += ggml_cuda_ramp_len(k++, f, 512); }
        CHECK(at == 512);
    }
    CHECK(ggml_cuda_ramp_len(0, 512, 512) == 512 && ggml_cuda_ramp_len(0, 4096, 512) == 512 && ggml_cuda_ramp_len(3, 64, 0) == 0);
    // the rule until 2026-11-29: every chunk 512 nodes. Qwen3.8's verify graph (8888 nodes): the card waits for the whole first launch call (measured 561 us)
    const double t_old = ggml_cuda_ramp_finish(512, 512, 8888, c);
    const double run   = 8888 * c.run_per_node;
    CHECK(t_old - run > 540.0 && t_old - run < 590.0);
    // the ramp: the card's idle time at the start falls by more than half, and the pick is a real ramp
    const int    first = ggml_cuda_ramp_first(512, 8888, c);
    const double t_new = ggml_cuda_ramp_finish(first, 512, 8888, c);
    CHECK(first < 512 && first >= 16);
    CHECK(t_new - run < 0.5 * (t_old - run));
    // a small graph (the MTP draft step, 134 nodes, one chunk before): the card starts sooner too
    const int first_s = ggml_cuda_ramp_first(512, 134, c);
    CHECK(first_s < 134);
    CHECK(ggml_cuda_ramp_finish(first_s, 512, 134, c) < ggml_cuda_ramp_finish(512, 512, 134, c) - 20.0);
    // a card that runs a node faster than a launch call queues it gains nothing from short chunks after the first: the pick still never finishes later than no ramp
    const ggml_cuda_ramp_cost slow_host = { 400.0, 3.0, 0.5 };
    for (int n : { 20, 134, 600, 8888 }) {
        CHECK(ggml_cuda_ramp_finish(ggml_cuda_ramp_first(512, n, slow_host), 512, n, slow_host) <= ggml_cuda_ramp_finish(512, 512, n, slow_host));
        CHECK(ggml_cuda_ramp_finish(ggml_cuda_ramp_first(512, n, c), 512, n, c) <= ggml_cuda_ramp_finish(512, 512, n, c));
    }
    // free launches: no ramp (a longer first chunk stays when nothing is gained)
    const ggml_cuda_ramp_cost free_launch = { 0.0, 0.0, 2.3 };
    CHECK(ggml_cuda_ramp_first(512, 8888, free_launch) == 512);
    if (g_fail) { fprintf(stderr, "%d failed\n", g_fail); return 1; }
    printf("ok: chunk ramp: verify graph first chunk %d nodes, idle %.0f -> %.0f us; draft graph first chunk %d nodes\n", first, t_old - run, t_new - run, first_s);
    return 0;
}
