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

    // the types of the files behind the set: a kernel for another quant is not called, one without a type or for a plain type may be
    const char * q8 = "_Z7mul_matIL9ggml_type8EEvPKf", * iq2 = "_Z7mul_matIL9ggml_type17EEvPKf", * f16 = "_Z7mul_matIL9ggml_type1EEvPKf";
    CHECK(!fa_set_other_type_fork("0:0:1:1@8,12,", q8, "0,1,") && fa_set_other_type_fork("0:0:1:1@8,12,", iq2, "0,1,"));
    CHECK(!fa_set_other_type_fork("0:0:1:1@8,12,", f16, "0,1,") && !fa_set_other_type_fork("0:0:1:1@8,12,", comb, "0,1,"));
    CHECK(fa_set_other_type_fork("0:0:1:1@1,", iq2, "0,1,") && !fa_set_other_type_fork("0:0:1:1", iq2, "0,1,")); // 17 is not 1; no list: every type
    CHECK(fa_set_has_fork("0:0:1:1@8,12,", 128, 128, 1, 1) && !fa_set_has_fork("0:0:1:1@8,12,", 128, 128, 8, 8));

    // a target and its draft: both models' heads, a K/V type outside the tiers stays out; one of them MLA: any head size, still only these types
    const std::string both = kvx_fa_spec(kvx_fa_dims({ { { 256, 256 } }, { { 128, 128 }, { 128, 128 } } }), {}, kvx_allowed(KVX_DEFAULT));
    CHECK(fa_set_has_fork(both.c_str(), 256, 256, 1, 1) && fa_set_has_fork(both.c_str(), 128, 128, 8, 8) && !fa_set_has_fork(both.c_str(), 112, 112, 1, 1));
    const std::string any = kvx_fa_spec(kvx_fa_dims({ {}, { { 128, 128 } } }), {}, kvx_allowed(KVX_DEFAULT));
    CHECK(fa_set_has_fork(any.c_str(), 576, 512, 1, 1) && fa_set_has_fork(any.c_str(), 128, 128, 2, 2) && !fa_set_has_fork(any.c_str(), 128, 128, 44, 44));

    // this case (PC1 3090, merge build): every kernel 2068 MiB, every flash-attention instance 1982, the set's 114. The old rule (all instances) gave the tail
    // 2068 MiB of kernels and a 1154 MiB tail on CUDA0; the set's kernels are 200
    const size_t all = 2068 * MiB, fa_all = 1982 * MiB, fa_set = 114 * MiB;
    CHECK(fa_kernels_bytes_fork(all, fa_all, fa_all) == all);   // the old rule: every instance
    CHECK(fa_kernels_bytes_fork(all, fa_all, fa_set) == 200 * MiB);
    CHECK(fa_kernels_bytes_fork(all, 0, fa_set) == all);         // not measured: every kernel
    CHECK(fa_kernels_bytes_fork(all, 3000 * MiB, fa_set) == all); // a measure that cannot be: every kernel

    // without NVML a measure counts only when the next agrees: within one 2 MiB granule (another program's 2 MiB allocation between steps still agrees,
    // its 4 MiB one does not)
    CHECK(kmeasure_agree_fork(2068 * MiB, 2068 * MiB));
    CHECK(kmeasure_agree_fork(2068 * MiB, 2070 * MiB) && kmeasure_agree_fork(2070 * MiB, 2068 * MiB));
    CHECK(!kmeasure_agree_fork(2068 * MiB, 2072 * MiB) && !kmeasure_agree_fork(0, 4 * MiB));
    if (g_fail) { fprintf(stderr, "test-fa-set-fork: %d failed\n", g_fail); return 1; }
    printf("test-fa-set-fork: ok\n");
    return 0;
}
