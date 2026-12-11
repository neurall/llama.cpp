// Unit test of the flash-attention set behind CUDA's tail area (ggml/src/ggml-cuda/fa-set-fork.h, src/llama-kvtier-fork.h kvx_fa_spec). No GPU, no model.
// build: cmake --build <dir> --target test-fa-set-fork;  run: ctest -R test-fa-set-fork
#include "../ggml/src/ggml-cuda/fa-set-fork.h"
#include "../src/llama-kvtier-fork.h"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    const size_t MiB = 1ull << 20;
    // kernel names of the merge build (cuobjdump of libggml-cuda.so, sm_86)
    const char * mla_tq = "_Z18flash_attn_ext_f16ILi576ELi512ELi4ELi4ELb0ELb1ELb0EL9ggml_type44ELS0_44ELb1ELi2EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";
    const char * mma256 = "_Z18flash_attn_ext_f16ILi256ELi256ELi16ELi1ELb0ELb0ELb0EL9ggml_type1ELS0_1ELb0ELi0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";
    const char * tile   = "_Z15flash_attn_tileILi112ELi112ELi2ELi1ELb1ELb0EL9ggml_type1ELS0_1ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";
    const char * vec    = "_Z18flash_attn_ext_vecILi256ELi2EL9ggml_type8ELS0_8ELb1ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";
    const char * comb   = "_Z26flash_attn_combine_resultsILi512EEvPKfPK6float2Pfi";
    int dk, dv, tk, tv;
    CHECK(fa_kernel_key_fork(mla_tq, dk, dv, tk, tv) && dk == 576 && dv == 512 && tk == 44 && tv == 44);
    CHECK(fa_kernel_key_fork(mma256, dk, dv, tk, tv) && dk == 256 && dv == 256 && tk == 1 && tv == 1);
    CHECK(fa_kernel_key_fork(tile, dk, dv, tk, tv) && dk == 112 && dv == 112 && tk == 1 && tv == 1);
    CHECK(fa_kernel_key_fork(vec, dk, dv, tk, tv) && dk == 256 && dv == 256 && tk == 8 && tv == 8);
    CHECK(!fa_kernel_key_fork(comb, dk, dv, tk, tv));   // no K/V pair: stays counted with the rest

    // Qwen3.8 (every attention layer 256/256, f16 caches, the default tiers f16, k8v8, k4v4 and RAM)
    const std::string spec = kvx_fa_spec({ { 256, 256 }, { 256, 256 } }, { { GGML_TYPE_F16, GGML_TYPE_F16 } }, kvx_allowed(KVX_DEFAULT));
    printf("Qwen3.8 set: %s\n", spec.c_str());
    CHECK(spec == "256:256:1:1;256:256:2:2;256:256:8:8");
    CHECK(fa_set_has_fork(spec.c_str(), 256, 256, 1, 1) && fa_set_has_fork(spec.c_str(), 256, 256, 8, 8) && fa_set_has_fork(spec.c_str(), 256, 256, 2, 2));
    CHECK(!fa_set_has_fork(spec.c_str(), 576, 512, 44, 44));   // a head size the model has not
    CHECK(!fa_set_has_fork(spec.c_str(), 256, 256, 44, 44));   // a tier the list does not allow
    CHECK(!fa_set_has_fork(spec.c_str(), 112, 112, 1, 1));
    CHECK(fa_set_has_fork("all", 576, 512, 44, 44));
    // MLA (dims unknown: any head size) with the tq tiers listed
    const std::string mla = kvx_fa_spec({}, {}, kvx_allowed("f16,k8tq,tq"));
    CHECK(fa_set_has_fork(mla.c_str(), 576, 512, 44, 44) && fa_set_has_fork(mla.c_str(), 576, 512, 8, 44) && !fa_set_has_fork(mla.c_str(), 576, 512, 8, 8));

    // this case (PC1 3090, merge build): every kernel 2068 MiB, every flash-attention instance 1982, the set's 114. The old rule (all instances) gave the tail
    // 2068 MiB of kernels and a 1154 MiB tail on CUDA0; the set's kernels are 200
    const size_t all = 2068 * MiB, fa_all = 1982 * MiB, fa_set = 114 * MiB;
    CHECK(fa_kernels_bytes_fork(all, fa_all, fa_all) == all);   // the old rule: every instance
    CHECK(fa_kernels_bytes_fork(all, fa_all, fa_set) == 200 * MiB);
    CHECK(fa_kernels_bytes_fork(all, 0, fa_set) == all);         // not measured: every kernel
    CHECK(fa_kernels_bytes_fork(all, 3000 * MiB, fa_set) == all); // a measure that cannot be: every kernel

    // the loader's layer split by free memory while the lazy probe held 1.26 GiB on CUDA0 (Qwen3.8 14k, 49 layers on two 6.8 GiB simulated cards, 2026-12-11):
    // 22 layers on CUDA0 where the release put 25 (load_tensors: the first card takes the layers il with il / n < its share of the free memory)
    {
        const size_t GiB = 1ull << 30, tot = 24 * GiB, f1 = (size_t) (6.8 * GiB), held = (size_t) (1.26 * GiB), f0 = f1 - held;
        auto first = [](double a, double b) { int n = 0; for (int il = 0; il < 49; ++il) { if ((double) il / 49 < a / (a + b)) { n++; } } return n; };
        CHECK(first((double) f0, (double) f1) == 22);                                                                   // the old reading
        CHECK(first((double) vram_free_seen_fork(f0, tot, held), (double) vram_free_seen_fork(f1, tot, 0)) == 25);       // the probe's hold counted as free
        CHECK(vram_free_seen_fork(tot - 1, tot, held) == tot);
    }
    // the walk where no symbol table names the instances (Windows): the Qwen3.8 set plans 3 pairs at 10 Q column counts and 5 GQA ratios, every one of the
    // set's pairs and nothing outside it; MLA's "any head size" walks every head size pair of its types; "all" every pair
    {
        static fa_walk_case_fork c[200000];
        const int n = fa_walk_fork(spec.c_str(), c, 200000);
        CHECK(n == 3 * 10 * 5);
        bool in_set = true, has[3] = {};
        for (int i = 0; i < n; ++i) {
            in_set = in_set && fa_set_has_fork(spec.c_str(), c[i].dk, c[i].dv, c[i].tk, c[i].tv);
            for (int k = 0; k < 3; ++k) { const int t[3] = { 1, 2, 8 }; if (c[i].tk == t[k] && c[i].nq == 1 && c[i].gqa == 16) { has[k] = true; } }
        }
        CHECK(in_set && has[0] && has[1] && has[2]);
        CHECK(fa_walk_fork("0:0:44:44", c, 0) == 12 * 10 * 5);   // counts with no room to fill
        CHECK(fa_walk_fork("all", c, 200000) == 12 * 9 * 9 * 10 * 5);
        CHECK(fa_walk_fork("", c, 200000) == 0);
    }
    if (g_fail) { fprintf(stderr, "test-fa-set-fork: %d failed\n", g_fail); return 1; }
    printf("test-fa-set-fork: ok\n");
    return 0;
}
