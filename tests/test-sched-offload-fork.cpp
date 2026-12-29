// test-sched-offload-fork: an attention's query norm of a layer whose weights lie in RAM: one token stays on the CPU, a prompt's pass goes to the card with its products.
// The failure it guards (2026-12-29): the card's rule counts rows, one token's query has a row a head (40 heads: "40 tokens"), so each of 28 layers sent one multiplication to
// the card and took it back: Gemma 4 31B, Muse-Glimmer 1.5 30B and Qwen3.8 27B on an 8 GB card answered 3-6 % slower. The card here is the CPU under another name.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"

#include <cstdio>
#include <initializer_list>

static ggml_backend_buffer_type card_buft;
static ggml_backend_buffer_type_t card_get_buft(ggml_backend_dev_t) { return &card_buft; }
static bool card_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == &card_buft; }
static enum ggml_backend_dev_type card_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static bool card_offload(ggml_backend_dev_t, const ggml_tensor * op) { return (op->op == GGML_OP_MUL_MAT ? op->ne[1] : ggml_nrows(op)) >= 32; }   // as the CUDA and Vulkan backends count

int main() {
    ggml_backend_load_all();
    ggml_backend_t card = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_device dev = *ggml_backend_get_device(card);
    dev.iface.get_type        = card_type;
    dev.iface.get_buffer_type = card_get_buft;
    dev.iface.supports_buft   = card_supports_buft;
    dev.iface.offload_op      = card_offload;
    card_buft = *ggml_backend_cpu_buffer_type();
    card_buft.device = &dev;
    card->device = &dev;

    const int64_t E = 512, D = 16, H = 40;
    ggml_context * w = ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * wq = ggml_new_tensor_2d(w, GGML_TYPE_F32, E, D * H), * norm = ggml_new_tensor_1d(w, GGML_TYPE_F32, D), * wo = ggml_new_tensor_2d(w, GGML_TYPE_F32, D * H, E);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(w, cpu);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(buf, 0);

    int failed = 0;
    for (int64_t tokens : { 1, 512 }) {
        ggml_backend_t both[2] = { card, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(both, nullptr, 2, 64, false, true);
        ggml_context * c = ggml_init({ 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, E, tokens);
        ggml_set_input(x);
        ggml_tensor * q = ggml_mul_mat(c, wq, x);
        ggml_tensor * n = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, q, D, H, tokens), 1e-6f), norm);
        ggml_tensor * o = ggml_mul_mat(c, wo, ggml_reshape_2d(c, n, D * H, tokens));
        ggml_set_output(o);
        ggml_cgraph * g = ggml_new_graph(c);
        ggml_build_forward_expand(g, o);
        const bool ran = ggml_backend_sched_graph_compute(sched, g) == GGML_STATUS_SUCCESS;
        ggml_backend_t want = tokens == 1 ? cpu : card;
        const bool right = ran && ggml_backend_sched_get_tensor_backend(sched, q) == want && ggml_backend_sched_get_tensor_backend(sched, n) == want && ggml_backend_sched_get_tensor_backend(sched, o) == want;
        printf("%s: %d tokens: product, norm and product on the %s, %d split%s\n", right ? "ok" : "FAILED", (int) tokens, tokens == 1 ? "CPU" : "card", ggml_backend_sched_get_n_splits(sched),
               ggml_backend_sched_get_n_splits(sched) == 1 ? "" : "s");
        failed += !right;
        ggml_backend_sched_free(sched);
        ggml_free(c);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(w);
    ggml_backend_free(card);
    ggml_backend_free(cpu);
    return failed ? 1 : 0;
}
