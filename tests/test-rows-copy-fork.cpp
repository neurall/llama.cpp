// Unit test of the CUDA rows copy pitch (ggml/src/ggml-cuda/rows-copy-fork.h). No GPU: tensors in a no_alloc context.
// build: cmake --build <dir> --target test-rows-copy-fork;  run: ctest -R test-rows-copy-fork
#include "../ggml/src/ggml-cuda/rows-copy-fork.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    // Inkling 2 + DSpark draft on 2 cards (2026-11-26): a one-row view of a [4096 x 64] f32 tensor, its nb[1] taken from a parent whose rows are wider
    ggml_tensor * parent = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 64);
    ggml_tensor * one    = ggml_view_2d(ctx, parent, 4096, 1, parent->nb[1], 0);
    ggml_tensor * dst1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 1);
    CHECK(ggml_cuda_rows_pitch(one) == ggml_row_size(GGML_TYPE_F32, 4096));   // own width, not the parent's nb[1]
    CHECK(ggml_cuda_rows_copy_ok(one, dst1));
    // a single row whose nb[1] is below its width (a view laid over the next row) still copies: its pitch is its own width
    ggml_tensor * narrow = ggml_view_2d(ctx, parent, 4096, 1, 16, 0);
    CHECK(ggml_cuda_rows_pitch(narrow) == ggml_row_size(GGML_TYPE_F32, 4096));
    CHECK(ggml_cuda_rows_copy_ok(narrow, dst1));
    // several gappy rows keep nb[1] as the pitch
    ggml_tensor * rows = ggml_view_2d(ctx, parent, 4096, 64, parent->nb[1], 0);
    ggml_tensor * dst  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 64);
    CHECK(ggml_cuda_rows_pitch(rows) == parent->nb[1]);
    CHECK(ggml_cuda_rows_copy_ok(rows, dst));
    // rows that overlap (pitch below the width) are no rows copy
    ggml_tensor * ovl = ggml_view_2d(ctx, parent, 4096, 2, 16, 0);
    ggml_tensor * dst2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 2);
    CHECK(!ggml_cuda_rows_copy_ok(ovl, dst2));
    // same layout: a plain copy, no rows copy
    CHECK(!ggml_cuda_rows_copy_ok(dst, dst));
    // what the copies of a view gather is what reading it element by element gives, in as few copies as its gaps allow
    const auto gathers = [&](const ggml_tensor * v, int64_t copies) {
        const ggml_tensor * whole = v->view_src;
        std::vector<uint8_t> mem(ggml_nbytes(whole)), got(ggml_row_size(v->type, v->ne[0]) * ggml_nrows(v), 0), want;
        for (size_t i = 0; i < mem.size(); ++i) { mem[i] = (uint8_t) (i * 2654435761u >> 13); }
        const size_t row = ggml_row_size(v->type, v->ne[0]);
        for (int64_t i3 = 0; i3 < v->ne[3]; ++i3) { for (int64_t i2 = 0; i2 < v->ne[2]; ++i2) { for (int64_t i1 = 0; i1 < v->ne[1]; ++i1) {
            const uint8_t * at = mem.data() + v->view_offs + i1 * v->nb[1] + i2 * v->nb[2] + i3 * v->nb[3];
            want.insert(want.end(), at, at + row);
        } } }
        const ggml_cuda_rows_plan p = ggml_cuda_rows_plan_of(v);
        for (int64_t b = 0; b < p.n[1]; ++b) { for (int64_t a = 0; a < p.n[0]; ++a) { for (int64_t r = 0; r < p.rows; ++r) {
            memcpy(got.data() + a * p.dst_step[0] + b * p.dst_step[1] + r * p.dst_pitch, mem.data() + v->view_offs + a * p.src_step[0] + b * p.src_step[1] + r * p.pitch, p.width);
        } } }
        return got == want && p.n[0] * p.n[1] == copies && p.pitch >= p.width && p.dst_pitch >= p.width;
    };
    // a layer's K inside the token-major record: 9580 cells of 32 KiB, the layer's heads one after the other in each (DeepSeek V4: one head, MiMo: 8)
    for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        const size_t es = ggml_row_size(type, 256);
        for (const int64_t heads : { 1, 8 }) {
            ggml_tensor * rec = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 958 * 32768);
            ggml_tensor * k   = ggml_view_4d(ctx, rec, 256, heads, 958, 1, es, 32768, 32768 * 958, 4096);
            k->type = type; k->nb[0] = ggml_type_size(type);
            CHECK(gathers(k, 1));
        }
    }
    // the same K with its heads outside (the attention's order), and two planes with gaps in both dims: the longer dim is the copy's rows
    ggml_tensor * f = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1 << 18);
    CHECK(gathers(ggml_view_4d(ctx, f, 16, 100, 8, 1, 2048, 64, 2048 * 100, 128), 8));
    CHECK(gathers(ggml_view_4d(ctx, f, 16, 3, 50, 2, 256, 4096, 4096 * 50, 64), 6));
    CHECK(gathers(ggml_view_4d(ctx, f, 16, 3, 50, 1, 64, 4096, 4096 * 50, 64), 1));
    CHECK(gathers(ggml_view_4d(ctx, f, 16, 1, 1, 7, 4096, 4096, 4096, 0), 1));
    CHECK(gathers(ggml_view_4d(ctx, f, 16, 5, 1, 1, 256, 1280, 1280, 0), 1));
    ggml_free(ctx);
    if (g_fail) { fprintf(stderr, "test-rows-copy-fork: %d failed\n", g_fail); return 1; }
    printf("test-rows-copy-fork: ok\n");
    return 0;
}
