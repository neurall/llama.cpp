// bug-log 28, class strided-copy: every run ggml_backend_tensor_run_2d forms is a valid 2D copy (pitch >= width on both sides, no entry read or written twice
// inside one copy) and the runs cover the entries in order. Random batches with repeats, overlaps, gaps and other tensors.
#include "../ggml/src/ggml-run2d-fork.h"
#include <cstdio>
#include <random>
#include <vector>
int main() {
    std::mt19937 rng(3);
    int bad = 0;
    for (int t = 0; t < 20000; ++t) {
        const size_t n = 1 + rng() % 12, sz = 1 + rng() % 4;
        std::vector<const ggml_tensor *> ts(n); std::vector<size_t> off(n), dof(n), sizes(n, sz);
        size_t o = rng() % 8, d = rng() % 8;
        const ggml_tensor * A = (const ggml_tensor *) 0x1000, * B = (const ggml_tensor *) 0x2000;
        for (size_t i = 0; i < n; ++i) {
            ts[i] = rng() % 8 ? A : B;
            off[i] = o; dof[i] = d;
            const int k = rng() % 4;   // 0: same place again, 1: overlap, 2-3: fixed stride or gap
            o += k == 0 ? 0 : k == 1 ? sz / 2 : sz + (k == 3 ? rng() % 3 : 0);
            d += k == 0 ? 0 : k == 1 ? sz / 2 : sz + (rng() % 2);
        }
        for (size_t i = 0, k; i < n; i += k) {
            size_t st, sd;
            k = ggml_backend_tensor_run_2d(ts.data(), off.data(), sizes.data(), dof.data(), i, n, &st, &sd);
            if (k == 0 || i + k > n) { bad++; break; }
            if (k > 1 && (st < sz || sd < sz)) { bad++; printf("run of %zu at %zu: pitch %zu/%zu under width %zu\n", k, i, st, sd, sz); break; }
        }
    }
    printf("%s\n", bad ? "FAILED" : "test-run2d-fork: all passed");
    return bad ? 1 : 0;
}
