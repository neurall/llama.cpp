// GPU test: a fused gate/up/GLU MMQ (MUL_MAT_ID) gives its gate and up no memory of their own. ggml_cuda_fusion_add_alloc_deps makes them views of the GLU
// where the compute will run the fused kernel (it writes the GLU only). Through the scheduler, as llama.cpp runs it: the result against the CPU, the compute
// buffer against the same graph with gate and up kept apart (marked as outputs: no fusion, no alias, the size the allocator gave before), and a small
// batch that does not fuse (no alias, still correct). Also the expert cache chain's form (GGML_FORK_MMID_SRC_TABLE the expert ids, _AUX the table expert -> block,
// as llama-graph mc_mm sets them; src[3]/src[4] are upstream's weight scales since the 12-19 upmerge).
// build: cmake --build <dir> --target test-fuse-alias-cuda-fork;  run: test-fuse-alias-cuda-fork [n_tokens] [n_expert]   (no CUDA card: skipped, exit 0)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-op-slots-fork.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static const int64_t n_embd = 2560, n_ff = 640, n_used = 10;   // a Qwen3.8 Flash layer (blk.*.ffn_{gate,up}_exps: 2560 x 640 x 512, 10 used)
static const ggml_type wtype = GGML_TYPE_IQ4_XS;

struct graph_t { ggml_context * ctx; ggml_cgraph * gf; ggml_tensor * x, * ids, * table, * gate, * up, * glu; };

// x [n_embd, n_tok] -> gate, up [n_ff, n_used, n_tok] -> swiglu
static graph_t build(ggml_tensor * wg, ggml_tensor * wu, int64_t n_expert, int64_t n_tok, bool keep_apart, bool chain) {
    graph_t g{};
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(ip);
    g.x   = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, n_embd, n_tok);
    g.ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_set_input(g.x); ggml_set_input(g.ids);
    ggml_tensor * cur = ggml_reshape_3d(g.ctx, g.x, n_embd, 1, n_tok);
    g.gate = ggml_mul_mat_id(g.ctx, wg, cur, g.ids);
    g.up   = ggml_mul_mat_id(g.ctx, wu, cur, g.ids);
    if (chain) {   // llama-graph mc_mm: the identity table, so the blocks are the experts
        g.table = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 1, n_expert);
        ggml_set_input(g.table);
        for (ggml_tensor * t : { g.gate, g.up }) { ggml_fork_mmid_set_src(t, GGML_FORK_MMID_SRC_TABLE, g.ids); ggml_fork_mmid_set_src(t, GGML_FORK_MMID_SRC_AUX, g.table); }
    }
    if (keep_apart) { ggml_set_output(g.gate); ggml_set_output(g.up); }
    g.glu = ggml_swiglu_split(g.ctx, g.gate, g.up);
    ggml_set_output(g.glu);
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, g.glu);
    return g;
}

int main(int argc, char ** argv) {
    const int64_t n_tok_big = argc > 1 ? atoll(argv[1]) : 2048;
    const int64_t n_expert  = argc > 2 ? atoll(argv[2]) : 512;
    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!gpu) { printf("no CUDA card: skipped\n"); return 0; }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);

    // the weights, the same bytes on the card and the host: 16 distinct experts, repeated
    ggml_init_params wp = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx_g = ggml_init(wp), * wctx_c = ggml_init(wp);
    ggml_tensor * wg_g = ggml_new_tensor_3d(wctx_g, wtype, n_embd, n_ff, n_expert), * wu_g = ggml_new_tensor_3d(wctx_g, wtype, n_embd, n_ff, n_expert);
    ggml_tensor * wg_c = ggml_new_tensor_3d(wctx_c, wtype, n_embd, n_ff, n_expert), * wu_c = ggml_new_tensor_3d(wctx_c, wtype, n_embd, n_ff, n_expert);
    ggml_backend_buffer_t wbuf_g = ggml_backend_alloc_ctx_tensors(wctx_g, gpu), wbuf_c = ggml_backend_alloc_ctx_tensors(wctx_c, cpu);
    ggml_backend_buffer_set_usage(wbuf_g, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    {
        const size_t eb = wg_g->nb[2];
        std::vector<float> f(n_embd * n_ff);
        std::vector<uint8_t> q(eb);
        for (int lane = 0; lane < 2; ++lane) {
            ggml_tensor * tg = lane ? wu_g : wg_g, * tc = lane ? wu_c : wg_c;
            for (int d = 0; d < 16; ++d) {
                for (float & v : f) { v = uni(rng); }
                ggml_quantize_chunk(wtype, f.data(), q.data(), 0, n_ff, n_embd, nullptr);
                for (int64_t e = d; e < n_expert; e += 16) {
                    ggml_backend_tensor_set(tg, q.data(), e * eb, eb);
                    ggml_backend_tensor_set(tc, q.data(), e * eb, eb);
                }
            }
        }
    }

    for (const bool chain : { false, true }) {
        for (const int64_t n_tok : { n_tok_big, (int64_t) 4 }) {
            std::vector<float> x(n_embd * n_tok);
            for (float & v : x) { v = uni(rng); }
            std::vector<int32_t> ids(n_used * n_tok), tbl(n_expert);
            std::vector<int32_t> order(n_expert);
            for (int e = 0; e < n_expert; ++e) { order[e] = e; tbl[e] = e; }
            for (int64_t t = 0; t < n_tok; ++t) {
                std::shuffle(order.begin(), order.end(), rng);
                for (int i = 0; i < n_used; ++i) { ids[t * n_used + i] = order[i]; }
            }

            // the CPU reference
            std::vector<float> ref(n_ff * n_used * n_tok);
            {
                graph_t g = build(wg_c, wu_c, n_expert, n_tok, false, false);
                ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
                CHECK(ggml_gallocr_alloc_graph(ga, g.gf));
                ggml_backend_tensor_set(g.x, x.data(), 0, ggml_nbytes(g.x));
                ggml_backend_tensor_set(g.ids, ids.data(), 0, ggml_nbytes(g.ids));
                ggml_backend_graph_compute(cpu, g.gf);
                ggml_backend_tensor_get(g.glu, ref.data(), 0, ggml_nbytes(g.glu));
                ggml_gallocr_free(ga);
                ggml_free(g.ctx);
            }

            size_t size[2] = {};
            for (const bool keep_apart : { true, false }) {
                ggml_backend_t backends[2] = { gpu, cpu };
                ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 2048, false, true);
                {   // a graph for the reserve, as llama.cpp does: the split points its nodes at the scheduler's copies, which a reset frees
                    graph_t g0 = build(wg_g, wu_g, n_expert, n_tok, keep_apart, chain);
                    CHECK(ggml_backend_sched_reserve(sched, g0.gf));
                    size[keep_apart ? 0 : 1] = ggml_backend_sched_get_buffer_size(sched, gpu);
                    ggml_backend_sched_reset(sched);
                    ggml_free(g0.ctx);
                }
                graph_t g = build(wg_g, wu_g, n_expert, n_tok, keep_apart, chain);
                CHECK(ggml_backend_sched_alloc_graph(sched, g.gf));
                ggml_backend_tensor_set(g.x, x.data(), 0, ggml_nbytes(g.x));
                ggml_backend_tensor_set(g.ids, ids.data(), 0, ggml_nbytes(g.ids));
                if (chain) { ggml_backend_tensor_set(g.table, tbl.data(), 0, ggml_nbytes(g.table)); }
                CHECK(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS);
                std::vector<float> out(ref.size());
                ggml_backend_tensor_get(g.glu, out.data(), 0, ggml_nbytes(g.glu));
                double err = 0, nrm = 0;
                for (size_t i = 0; i < out.size(); ++i) { err += (out[i] - ref[i]) * (double) (out[i] - ref[i]); nrm += ref[i] * (double) ref[i]; }
                const double nmse = err / nrm;
                const bool aliased = g.gate->view_src == g.glu && g.up->view_src == g.glu;
                printf("chain=%d n_tok=%-5lld keep_apart=%d: gate/up views of the GLU %d, nmse %.2e, compute buffer %.2f MiB\n",
                    chain, (long long) n_tok, keep_apart, aliased, nmse, size[keep_apart ? 0 : 1] / 1048576.0);
                CHECK(std::isfinite(nmse) && nmse < 5e-4);
                if (keep_apart || n_tok <= 16) { CHECK(!aliased); }
                if (!keep_apart && n_tok >= 256) { CHECK(aliased); }
                ggml_backend_sched_free(sched);
                ggml_free(g.ctx);
            }
            const double saved = (double) size[0] - (double) size[1];
            const double expect = 2.0 * n_used * n_ff * sizeof(float) * n_tok;
            printf("chain=%d n_tok=%-5lld: saved %.0f bytes = %.0f bytes a token (2 x n_used x n_ff x 4 = %.0f)\n",
                chain, (long long) n_tok, saved, saved / n_tok, expect / n_tok);
            if (n_tok >= 256) { CHECK(saved >= 0.99 * expect); }
        }
    }

    ggml_backend_buffer_free(wbuf_g); ggml_backend_buffer_free(wbuf_c);
    ggml_free(wctx_g); ggml_free(wctx_c);
    ggml_backend_free(gpu); ggml_backend_free(cpu);
    printf("test-fuse-alias-cuda-fork: %s (%d failures)\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
