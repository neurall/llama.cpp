// Which matvecs of one input may share a launch (upstream #34307 with the fork's rule, ggml-cuda/fusion.cu, ggml_cuda_matvec_joins_fork): Q, K and V of a layer are put side by
// side, a gate that is multiplied with what the attention made of them stays where it is, also when it comes first. Only the order of the nodes is looked at, the results are the
// business of test-backend-ops (MUL_MAT_GROUP) and test-backend-sched. GGML_CUDA_MMVQ_GROUPS=0|1 in the environment checks the other two rules.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const auto group = reg ? (void (*)(ggml_backend_t, ggml_cgraph *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fork_group_matvecs_fork") : nullptr;
    if (group == nullptr) { printf("no GPU backend that groups matvecs: nothing to test\n"); return 0; }
    const char * env  = getenv("GGML_CUDA_MMVQ_GROUPS");
    const int    rule = env ? atoi(env) : 2;
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

    ggml_context * cs = ggml_init({ 4 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor  * w  = ggml_new_tensor_2d(cs, GGML_TYPE_Q8_0, 256, 256);
    ggml_tensor  * x  = ggml_new_tensor_1d(cs, GGML_TYPE_F32, 256);
    ggml_tensor  * pos = ggml_new_tensor_1d(cs, GGML_TYPE_I32, 1);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(cs, backend);

    int bad = 0;
    // each word is one node: q, k, v, g are matvecs of x, Q, K, V what a launch makes of them, A the attention (Q and V), o the gated result, p a and b multiplied at once
    const auto check = [&](const char * name, const char * nodes, const char * by_rule_2, const char * by_rule_1) {
        ggml_context * c  = ggml_init({ 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_cgraph  * gf = ggml_new_graph(c);
        ggml_tensor  * at[128] = {};
        for (const char * n = nodes; *n; ++n) {
            ggml_tensor * t = nullptr;
            switch (*n) {
                case 'A': t = ggml_add(c, at[(int) 'Q'], at[(int) 'V']); break;
                case 'o': t = ggml_mul(c, at[(int) 'A'], at[(int) 's']); break;
                case 's': t = ggml_sigmoid(c, at[(int) 'g']); break;
                case 'p': t = ggml_mul(c, at[(int) 'a'], at[(int) 'b']); break;
                case 'Q': case 'K': case 'V': t = ggml_rope(c, at[*n - 'A' + 'a'], pos, 256, 0); break;   // an elementwise op would run in the matvec's own launch
                case 'e': t = ggml_sqr(c, x); break;
                default:  t = ggml_mul_mat(c, w, x); break;
            }
            at[(int) *n] = t;
            ggml_set_name(t, std::string(1, *n).c_str());
            ggml_build_forward_expand(gf, t);
        }
        group(backend, gf);
        std::string got;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) { got += ggml_graph_node(gf, i)->name; }
        const std::string want = rule == 0 ? nodes : rule == 1 ? by_rule_1 : by_rule_2;
        printf("%-44s %s -> %s, expected %s: %s\n", name, nodes, got.c_str(), want.c_str(), got == want ? "ok" : "FAILED");
        bad += got != want;
        ggml_free(c);
    };
    check("Q, K, V side by side, the gate stays",   "qQkKvVAgso", "qkvQKVAgso", "qkvgQKVAso");
    check("a gate that comes first stays alone",    "gsqQkKvVAo", "gsqkvQKVAo", "gqkvsQKVAo");
    check("two that one launch reads at once share", "aebp",      "abep",       "abep");

    ggml_backend_buffer_free(buf);
    ggml_free(cs);
    ggml_backend_free(backend);
    printf(bad ? "%d of 3 FAILED\n" : "all ok (%d failed)\n", bad);
    return bad != 0;
}
