// fork: the CUDA driver holds a limited number of launches a stream; past it the launching thread waits until the card has worked some off, and a thread that serves two cards then
// leaves the other one without work (Qwen3.8 27B, 2026-12-26: the first card stood still 84-93 ms of a 2048-token prompt). The backend asks for the largest queue (4093 launches), but
// the driver reads the wish once, at its first call: since 2026-12-16 that call came first and the queue stayed at 1021. Checked by what it does: long work, then 2000 small kernels
// behind it on the same stream: launching them must end long before the work does. No CUDA card, or a queue size set by hand: nothing to check.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main() {
    if (getenv("CUDA_SCALE_LAUNCH_QUEUES")) { printf("launch queue: CUDA_SCALE_LAUNCH_QUEUES is set by hand, not checked\n"); return 0; }
#if defined(_WIN32)
    _putenv_s("GGML_CUDA_DISABLE_GRAPHS", "1");
#else
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);   // a captured graph is one launch: here every kernel is launched
#endif
    ggml_backend_load_all();
    int bad = 0, seen = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (strncmp(ggml_backend_dev_name(dev), "CUDA", 4) != 0) { continue; }
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (!be) { printf("FAIL  %s: no backend\n", ggml_backend_dev_name(dev)); ++bad; continue; }
        const int n_big = 200, n_small = 2000;
        ggml_init_params ip = { ggml_tensor_overhead() * (n_big + n_small + 8) + ggml_graph_overhead_custom(n_big + n_small + 8, false), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64 << 20), * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        ggml_cgraph * g = ggml_new_graph_custom(ctx, n_big + n_small + 8, false);
        for (int k = 0; k < n_big; ++k) { ggml_build_forward_expand(g, ggml_scale_inplace(ctx, a, 1.001f)); }
        for (int k = 0; k < n_small; ++k) { ggml_build_forward_expand(g, ggml_scale_inplace(ctx, x, 1.001f)); }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
        if (!buf) { printf("      %s: no room for the test, not checked\n", ggml_backend_dev_name(dev)); ggml_free(ctx); ggml_backend_free(be); continue; }
        ggml_backend_buffer_clear(buf, 0);
        ggml_backend_synchronize(be);
        const int64_t t0 = ggml_time_us();
        const bool ran = ggml_backend_graph_compute_async(be, g) == GGML_STATUS_SUCCESS;
        const int64_t t1 = ggml_time_us();
        ggml_backend_synchronize(be);
        const int64_t t2 = ggml_time_us();
        const bool ok = ran && t1 - t0 < (t2 - t0) / 2;
        printf("%s  %s: %d launches queued in %.1f ms, the card done after %.1f ms\n", ok ? "OK  " : "FAIL", ggml_backend_dev_name(dev), n_big + n_small, (t1 - t0) / 1e3, (t2 - t0) / 1e3);
        bad += !ok; ++seen;
        ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
    }
    printf("launch queue: %d cards checked, %d failed\n", seen, bad);
    return bad ? 1 : 0;
}
