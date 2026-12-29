// A context keeps several graphs and one sampler serves them all: a graph that runs again must get the sampler's random number in its own input tensor, not in the
// one of the graph built last (found by reading, 2026-12-29)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama.h"

#include <cstdio>
#include <vector>

LLAMA_API void llama_sampler_inputs_fork(struct llama_sampler * smpl, std::vector<std::vector<ggml_tensor *>> & st, size_t & at, bool save);

static ggml_tensor * build(ggml_context * ctx, llama_sampler * smpl) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_tensor * logits = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    ggml_set_name(logits, "logits");
    llama_sampler_data data = { logits, nullptr, nullptr, nullptr };
    smpl->iface->backend_reset(smpl);
    smpl->iface->backend_apply(smpl, ctx, gf, &data);
    return ggml_get_tensor(ctx, "uniform_0");
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(1234));
    if (!smpl->iface->backend_init(smpl, ggml_backend_get_default_buffer_type(cpu), 1)) { printf("FAIL: no backend sampling on the CPU\n"); return 1; }

    ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx[2] = { ggml_init(p), ggml_init(p) };
    ggml_backend_buffer_t buf[2];
    ggml_tensor * uni[2];
    std::vector<std::vector<ggml_tensor *>> kept[2];
    for (int g = 0; g < 2; ++g) {
        uni[g] = build(ctx[g], smpl);
        if (!uni[g]) { printf("FAIL: no input tensor\n"); return 1; }
        size_t at = 0;
        llama_sampler_inputs_fork(smpl, kept[g], at, true);
        buf[g] = ggml_backend_alloc_ctx_tensors(ctx[g], cpu);
        const float none = -1.0f;
        ggml_backend_tensor_set(uni[g], &none, 0, sizeof none);
    }
    int bad = 0;
    for (int g = 0; g < 2; ++g) {   // the first graph again after the second was built, then the second
        size_t at = 0;
        llama_sampler_inputs_fork(smpl, kept[g], at, false);
        smpl->iface->backend_set_input(smpl);
        float v[2];
        for (int k = 0; k < 2; ++k) { ggml_backend_tensor_get(uni[k], &v[k], 0, sizeof v[k]); }
        const bool ok = v[g] >= 0.0f && (g == 1 || v[1] == -1.0f);
        if (!ok) { printf("FAIL: graph %d ran, inputs are now %g and %g\n", g, v[0], v[1]); bad++; }
    }
    for (int g = 0; g < 2; ++g) { ggml_backend_buffer_free(buf[g]); ggml_free(ctx[g]); }
    llama_sampler_free(smpl);
    ggml_backend_free(cpu);
    printf("%s\n", bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
