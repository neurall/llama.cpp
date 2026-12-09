// fork: the MSA decode gather (src/llama-msa-gather-fork.h) reads K/V cells by their own stride. A cache whose cells are strided rows (the growing
// record) must give the same rows as a plain one; the old view merging (head, cell) into one row index (stride nb[1]) is right only for plain cells.
// CPU only, no model.
#include "ggml.h"
#include "ggml-cpu.h"
#include "../src/llama-msa-gather-fork.h"

#include <cstdio>
#include <cstring>
#include <vector>

static int g_fails = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fails; } } while (0)

// pad: floats added after each cell's heads (0 = plain cells). old_view: the previous gather, for the comparison.
static std::vector<float> run(int64_t pad, bool old_view) {
    const int64_t D = 8, HKV = 2, Hd = 2, n_kv = 37, ns = 2, per = 6;
    ggml_init_params ip = { 64u*1024*1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const int64_t cell = D*HKV + pad;   // floats a cell takes
    ggml_tensor * big = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cell, n_kv, ns);
    for (int64_t i = 0; i < ggml_nelements(big); ++i) { ((float *) big->data)[i] = (float) ((i*31) % 997); }
    ggml_tensor * c = ggml_view_4d(ctx, big, D, HKV, n_kv, ns, D*sizeof(float), cell*sizeof(float), cell*n_kv*sizeof(float), 0);
    ggml_tensor * tokc = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, per*Hd, ns);
    for (int64_t s = 0; s < ns; ++s) { for (int64_t j = 0; j < per*Hd; ++j) { ((int32_t *) tokc->data)[s*per*Hd + j] = (int32_t) ((j*5 + s*3 + 1) % n_kv); } }
    ggml_tensor * out;
    if (old_view) {   // rows (cell*HKV + head) through one stride nb[1]
        ggml_tensor * tr = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, per*Hd, ns);
        for (int64_t s = 0; s < ns; ++s) { for (int64_t j = 0; j < per*Hd; ++j) { ((int32_t *) tr->data)[s*per*Hd + j] = ((int32_t *) tokc->data)[s*per*Hd + j]*(int32_t) HKV + (int32_t) (j/per); } }
        ggml_tensor * k3 = ggml_view_3d(ctx, c, D, HKV*n_kv, ns, c->nb[1], c->nb[3], 0);
        out = ggml_get_rows(ctx, k3, tr);
    } else {
        out = llama_msa_gather_group_heads_fork(ctx, c, D, HKV, n_kv, ns, tokc, per, Hd);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 2) == GGML_STATUS_SUCCESS);
    // the rows it must give: head g of cell tokc[j] for column j of group g = j/per
    std::vector<float> got((size_t) ggml_nelements(out)), ref(got.size());
    for (int64_t s = 0; s < ns; ++s) {
        for (int64_t j = 0; j < per*Hd; ++j) {
            const int64_t g = j/per, cl = ((int32_t *) tokc->data)[s*per*Hd + j];
            for (int64_t d = 0; d < D; ++d) {
                ref[(size_t) ((s*per*Hd + j)*D + d)] = ((float *) big->data)[s*cell*n_kv + cl*cell + g*D + d];
            }
        }
    }
    memcpy(got.data(), out->data, got.size()*sizeof(float));
    std::vector<float> diff(got.size());
    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i) { bad += got[i] != ref[i]; }
    ggml_free(ctx);
    return std::vector<float>{ (float) bad };
}

int main() {
    CHECK(run(0, false)[0] == 0);    // plain cells, the new gather
    CHECK(run(5, false)[0] == 0);    // strided cells (5 floats of record between cells), the new gather
    CHECK(run(0, true)[0] == 0);     // plain cells: the old view was right
    CHECK(run(5, true)[0] != 0);     // strided cells: the old view read the wrong rows (this is the bug)
    if (g_fails) { fprintf(stderr, "%d failed\n", g_fails); return 1; }
    printf("test-msa-gather-fork: ok\n");
    return 0;
}
