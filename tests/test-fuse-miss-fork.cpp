// fork: ggml/src/ggml-cuda/fuse-miss-fork.h: a pattern that has one kernel and ran node by node is found by its data, in any order and format, and nothing else is
#include "../ggml/src/ggml-cuda/fuse-miss-fork.h"

#include <cstdio>
#include <functional>

static int bad = 0;

// what: the pattern that must be named, "": none. fused: nodes that ran in a kernel with others
static void check(const char * name, const std::string & what, const std::string & why, const std::function<ggml_tensor * (ggml_context *)> & build, const std::set<std::string> & fused = {}) {
    ggml_context * ctx = ggml_init({ 1 << 20, nullptr, true });
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, build(ctx));
    ggml_cuda_fuse_miss_fork m(g);
    for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
        const ggml_tensor * t = ggml_graph_node(g, i);
        if (t == ggml_cuda_fuse_miss_fork::through(t) && !fused.count(t->name)) { m.ran_alone(i); }
    }
    bool ok = what.empty() ? m.found.empty() : m.found.size() == 1 && m.found.begin()->first.rfind(what + ": ", 0) == 0 && m.found.begin()->first.find(why) != std::string::npos;
    printf("  %-62s %s\n", name, ok ? "OK" : "FAILED");
    if (!ok) { for (const auto & kv : m.found) { printf("    found %s, first%s\n", kv.first.c_str(), kv.second.first.c_str()); } }
    bad += !ok;
    ggml_free(ctx);
}

int main() {
    const auto F = GGML_TYPE_F32;
    const auto named = [](ggml_tensor * t, const char * n) { ggml_set_name(t, n); return t; };
    const auto vec = [&](ggml_context * c, int64_t n = 64, int64_t m = 4) { ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, m); ggml_set_input(t); return t; };
    const auto glu = [&](ggml_context * c, bool apart) {
        ggml_tensor * x = vec(c), * up = ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 64, 128), x), * gate = ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 64, 128), apart ? ggml_sqr(c, x) : x);
        return ggml_glu_split(c, named(gate, "gate"), named(up, "up"), GGML_GLU_OP_SWIGLU);
    };
    check("gate, up and GLU", "gate, up and GLU", "shape", [&](ggml_context * c) { return named(glu(c, false), "glu"); });
    check("the same, fused", "", "", [&](ggml_context * c) { return named(glu(c, false), "glu"); }, { "gate", "up", "glu" });
    check("gate and up of two inputs are no pattern", "", "", [&](ggml_context * c) { return glu(c, true); });
    check("norm and its weight", "norm and its weight", "shape", [&](ggml_context * c) { return ggml_mul(c, ggml_rms_norm(c, vec(c), 1e-6f), ggml_new_tensor_1d(c, F, 64)); });
    check("the weight first", "norm and its weight", "", [&](ggml_context * c) { return ggml_mul(c, ggml_new_tensor_2d(c, F, 64, 4), ggml_rms_norm(c, vec(c), 1e-6f)); });
    check("another node in between", "norm and its weight", "other nodes stand between", [&](ggml_context * c) { // the weight comes through a node that is laid after the norm
        ggml_tensor * n = ggml_rms_norm(c, vec(c), 1e-6f), * o = ggml_sqr(c, vec(c)), * w = ggml_mul(c, n, ggml_new_tensor_1d(c, F, 64));
        w->src[2] = o; // read by it: laid between the two
        return w;
    });
    check("a norm that a second node reads", "", "", [&](ggml_context * c) {
        ggml_tensor * n = ggml_rms_norm(c, vec(c), 1e-6f);
        return ggml_sub(c, ggml_mul(c, n, ggml_new_tensor_1d(c, F, 64)), n);
    });
    check("matmul and its bias", "matmul and its bias", "", [&](ggml_context * c) { return ggml_add(c, ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q4_0, 64, 64), vec(c)), ggml_new_tensor_1d(c, F, 64)); });
    check("a residual is no bias", "", "", [&](ggml_context * c) { ggml_tensor * x = vec(c); return ggml_add(c, ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q4_0, 64, 64), x), x); });
    check("rope and its write", "rope and its write to the KV", "", [&](ggml_context * c) {
        ggml_tensor * pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4), * x = ggml_reshape_3d(c, vec(c, 64, 4), 16, 4, 4);
        return ggml_cpy(c, ggml_rope(c, x, pos, 16, 0), ggml_new_tensor_3d(c, GGML_TYPE_F16, 16, 4, 4));
    });
    check("gate function and product", "gate function and product", "", [&](ggml_context * c) { return ggml_mul(c, ggml_sigmoid(c, vec(c)), vec(c)); });
    check("soft cap", "soft cap", "", [&](ggml_context * c) { return ggml_scale(c, ggml_tanh(c, ggml_scale(c, vec(c), 0.1f)), 10.0f); });
    check("relu squared", "relu squared", "", [&](ggml_context * c) { return ggml_sqr(c, ggml_relu(c, vec(c))); });
    check("snake", "snake", "", [&](ggml_context * c) { ggml_tensor * x = vec(c), * a = ggml_new_tensor_2d(c, F, 64, 1), * b = ggml_new_tensor_2d(c, F, 64, 1); return ggml_add(c, x, ggml_mul(c, ggml_sqr(c, ggml_sin(c, ggml_mul(c, x, a))), b)); });
    check("router", "router: weights and picks", "", [&](ggml_context * c) { return ggml_argsort(c, ggml_soft_max(c, vec(c)), GGML_SORT_ORDER_DESC); });
    check("the experts' weighted sum", "the experts' weighted sum", "", [&](ggml_context * c) {
        ggml_tensor * e = ggml_new_tensor_3d(c, F, 64, 2, 4), * p = ggml_mul(c, e, ggml_new_tensor_3d(c, F, 1, 2, 4));
        return ggml_add(c, ggml_view_2d(c, p, 64, 4, p->nb[2], 0), ggml_view_2d(c, p, 64, 4, p->nb[2], p->nb[1]));
    });
    printf("%s\n", bad ? "missed fusions: FAILED" : "missed fusions: all passed");
    return bad != 0;
}
