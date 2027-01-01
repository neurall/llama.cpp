// fork: an operation the card refuses runs on the CPU without an error. Every type a weight may have is asked for with every operation that reads weights; what is known to be refused stands below
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdio>
#include <set>
#include <string>

int main() {
    ggml_backend_load_all();
    int bad = 0, n_cards = 0;
    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) { continue; }
        n_cards++;
        int n = 0;
        for (int i = 0; i < GGML_TYPE_COUNT; i++) {
            const ggml_type type = (ggml_type) i;
            if (ggml_blck_size(type) == 0 || ggml_type_size(type) == 0 || type == GGML_TYPE_I8 || type == GGML_TYPE_I16 || type == GGML_TYPE_I32 || type == GGML_TYPE_I64 || type == GGML_TYPE_F64 || type == GGML_TYPE_Q8_1 || type == GGML_TYPE_Q8_K || type == GGML_TYPE_TBQ3_0) { continue; } // no weights: a form only matmuls use inside, a form of the KV
            ggml_context * ctx = ggml_init({ 1 << 20, nullptr, true });
            const int64_t n_in = 1024, n_out = 256;
            ggml_tensor * w = ggml_new_tensor_2d(ctx, type, n_in, n_out), * ws = ggml_new_tensor_3d(ctx, type, n_in, n_out, 8);
            const bool needs = ggml_needs_scale(type);
            ggml_tensor * scale = needs ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr, * scales = needs ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8) : nullptr; // it comes with a scale
            const auto ask = [&](const char * what, ggml_tensor * t) {
                n++;
                if (!ggml_backend_dev_supports_op(dev, t)) { printf("  REFUSED by %s: %s %s\n", ggml_backend_dev_name(dev), what, ggml_type_name(type)); bad++; }
            };
            for (const int64_t rows : { 1, 4, 512 }) {
                ask(rows == 1 ? "matmul, 1 row, of" : rows == 4 ? "matmul, 4 rows, of" : "matmul, 512 rows, of", ggml_mul_mat_ext(ctx, w, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, rows), scale, nullptr));
                ask(rows == 1 ? "expert matmul, 1 row, of" : rows == 4 ? "expert matmul, 4 rows, of" : "expert matmul, 512 rows, of",
                        ggml_mul_mat_id_ext(ctx, ws, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, 2, rows), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, rows), scales, nullptr));
            }
            if (!needs) { ask("rows taken from", ggml_get_rows(ctx, w, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 16))); } // no model keeps its embeddings with a scale
            ggml_free(ctx);
        }
        printf("%s: %d questions\n", ggml_backend_dev_name(dev), n);
    }
    printf("%s\n", bad ? "card refuses: FAILED" : n_cards ? "card refuses: nothing" : "card refuses: no card here");
    return bad != 0;
}
