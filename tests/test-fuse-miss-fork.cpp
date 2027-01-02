// fork: ggml/src/ggml-cuda/fuse-miss-fork.h: a pattern that has one kernel and ran node by node is found by its data, in any order and format, and nothing else is
#include "../ggml/src/ggml-cuda/fuse-miss-fork.h"
#include "../ggml/src/ggml-cuda/chain-share-fork.h"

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
#ifndef _WIN32
    {   // a switch for each fix: named alone or among others, never by a part of a name
        unsetenv("GGML_CUDA_FUSE_OFF");
        bool ok = ggml_cuda_fuse_on_fork("first-norm");
        setenv("GGML_CUDA_FUSE_OFF", "GLU+first-norm", 1);
        ok = ok && !ggml_cuda_fuse_on_fork("first-norm") && ggml_cuda_fuse_on_fork("norm") && ggml_cuda_fuse_on_fork("sum-rows");
        unsetenv("GGML_CUDA_FUSE_OFF");
        printf("  %-62s %s\n", "a switch for each fix", ok ? "OK" : "FAILED");
        bad += !ok;
    }
#endif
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
    check("matmul and its bias", "matmul and its bias", "", [&](ggml_context * c) { return ggml_add(c, ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q4_0, 64, 64), vec(c, 64, 1)), ggml_new_tensor_1d(c, F, 64)); });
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
    check("the first layer's residual is no bias", "", "", [&](ggml_context * c) {   // another split made it: a copy without a source
        return ggml_add(c, ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q4_0, 64, 64), vec(c)), named(ggml_new_tensor_2d(c, F, 64, 4), "CUDA0#embd#0"));
    });
    check("one bias for many rows has no kernel", "", "", [&](ggml_context * c) { return ggml_add(c, ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q4_0, 64, 64), vec(c)), ggml_new_tensor_1d(c, F, 64)); });
    check("a gate of one number a row has no kernel", "", "", [&](ggml_context * c) { return ggml_mul(c, vec(c), ggml_sigmoid(c, vec(c, 1))); });
    check("the gate in another shape", "gate function and product", "", [&](ggml_context * c) { return ggml_mul(c, ggml_reshape_3d(c, ggml_sigmoid(c, vec(c)), 16, 4, 4), ggml_reshape_3d(c, vec(c), 16, 4, 4)); });
    check("a turned rope and its copy are no pattern", "", "", [&](ggml_context * c) {
        ggml_tensor * r = ggml_rope(c, ggml_reshape_3d(c, vec(c, 64, 4), 16, 4, 4), ggml_new_tensor_1d(c, GGML_TYPE_I32, 4), 16, 0);
        return ggml_cpy(c, ggml_permute(c, r, 0, 2, 1, 3), ggml_new_tensor_3d(c, F, 16, 4, 4));
    });
    {   // a size that no kernel is made for is told apart from a matcher that fails
        ggml_context * c = ggml_init({ 1 << 20, nullptr, true });
        ggml_cgraph * g = ggml_new_graph(c);
        ggml_build_forward_expand(g, glu(c, false));
        ggml_cuda_fuse_miss_fork m(g);
        m.no_kernel = [](const ggml_tensor *, const ggml_tensor * b, const ggml_tensor *) { return b ? "five rows" : nullptr; };
        for (int i = 0; i < ggml_graph_n_nodes(g); i++) { m.ran_alone(i); }
        const bool ok = m.found.empty() && m.sized.size() == 1 && m.sized.begin()->first == "gate, up and GLU: five rows";
        printf("  %-62s %s\n", "a size without a kernel is no miss", ok ? "OK" : "FAILED");
        bad += !ok;
        ggml_free(c);
    }
    {   // the views of leaves move to the front: the norm keeps its weight, the experts' products their sum, and what reads a moved view goes behind it
        ggml_context * c = ggml_init({ 1 << 20, nullptr, true });
        ggml_tensor * x = vec(c), * n = ggml_rms_norm(c, x, 1e-6f), * m = ggml_mul(c, n, ggml_new_tensor_1d(c, F, 64)), * q = ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 64, 64), m);
        ggml_tensor * kv = ggml_view_1d(c, ggml_new_tensor_1d(c, F, 64), 64, 0), * r = ggml_add(c, m, kv);
        const size_t norm = ggml_cuda_lead_fork(n, { m, q }, { kv }, { n, m, q, kv }), reads = ggml_cuda_lead_fork(n, { m, r, q }, { kv }, { n, m, r, q, kv });
        ggml_tensor * e = ggml_mul(c, ggml_new_tensor_3d(c, F, 64, 2, 4), ggml_new_tensor_3d(c, F, 1, 2, 4)), * a = ggml_view_2d(c, e, 64, 4, e->nb[2], 0), * b = ggml_view_2d(c, e, 64, 4, e->nb[2], e->nb[1]);
        ggml_tensor * sum = ggml_add(c, a, b), * o = ggml_sqr(c, sum);
        const size_t moe = ggml_cuda_lead_fork(e, { a, b, sum, o }, { kv }, { e, a, b, sum, o, kv }), none = ggml_cuda_lead_fork(q, { r }, { kv }, { q, r, kv });
        const bool ok = norm == 1 && reads == 1 && moe == 3 && none == 0;
        printf("  %-62s %s\n", "the first pattern of a graph stays whole", ok ? "OK" : "FAILED");
        bad += !ok;
        ggml_free(c);
    }
    {   // a split that begins with the gate of an FFN: its up and the GLU stay with it, with a bias each too; an up that reads a moved view, or a GLU of something else, does not
        ggml_context * c = ggml_init({ 1 << 20, nullptr, true });
        const auto mm = [&](ggml_tensor * x) { return ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 64, 64), x); };
        ggml_tensor * x = vec(c), * y = vec(c), * v = ggml_view_1d(c, ggml_new_tensor_1d(c, F, 64), 64, 0);
        ggml_tensor * gate = mm(x), * up = mm(x), * glu = ggml_glu_split(c, gate, up, GGML_GLU_OP_SWIGLU), * down = mm(glu);
        const size_t plain = ggml_cuda_lead_fork(gate, { up, glu, down }, { v }, { gate, up, glu, down, v });
        ggml_tensor * gb = ggml_add(c, gate, ggml_new_tensor_1d(c, F, 64)), * ub = ggml_add(c, up, ggml_new_tensor_1d(c, F, 64)), * glub = ggml_glu_split(c, gb, ub, GGML_GLU_OP_SWIGLU);
        const size_t bias = ggml_cuda_lead_fork(gate, { gb, up, ub, glub }, { v }, { gate, gb, up, ub, glub, v });
        ggml_tensor * other = mm(y), * glu2 = ggml_glu_split(c, gate, other, GGML_GLU_OP_SWIGLU), * upv = ggml_mul_mat(c, ggml_view_2d(c, ggml_new_tensor_2d(c, F, 64, 64), 64, 64, 256, 0), x);
        ggml_tensor * gluv = ggml_glu_split(c, gate, upv, GGML_GLU_OP_SWIGLU);
        const size_t inputs = ggml_cuda_lead_fork(gate, { other, glu2 }, { v }, { gate, other, glu2, v });
        const size_t moved = ggml_cuda_lead_fork(gate, { upv, gluv }, { upv->src[0] }, { gate, upv, gluv, upv->src[0] });
        const bool ok = plain == 2 && bias == 4 && inputs == 0 && moved == 0;
        printf("  %-62s %s\n", "a gate at the front keeps its up and the GLU", ok ? "OK" : "FAILED");
        bad += !ok;
        ggml_free(c);
    }
    {   // a split that begins with a rope: its write to the KV stays behind it, though the KV's view moves to the front; a view of memory that the graph still has to find does not allow it
        ggml_context * c = ggml_init({ 1 << 20, nullptr, true });
        ggml_tensor * kv = ggml_new_tensor_2d(c, F, 256, 8), * v = ggml_view_2d(c, kv, 256, 4, kv->nb[1], 0), * rows = ggml_new_tensor_1d(c, GGML_TYPE_I64, 1);
        ggml_tensor * rope = ggml_rope(c, ggml_new_tensor_3d(c, F, 64, 4, 1), ggml_new_tensor_1d(c, GGML_TYPE_I32, 1), 64, 0), * flat = ggml_view_2d(c, rope, 256, 1, rope->nb[2], 0);
        ggml_tensor * set = ggml_set_rows(c, v, flat, rows);
        const auto lead = [&] { return ggml_cuda_lead_fork(rope, { flat, set }, { v }, { rope, flat, set, v }); };
        const size_t unknown = lead();
        kv->buffer = reinterpret_cast<ggml_backend_buffer *>(kv);   // only asked whether there is one
        const bool ok = unknown == 1 && lead() == 2;
        printf("  %-62s %s\n", "a rope at the front keeps its write to the KV", ok ? "OK" : "FAILED");
        bad += !ok;
        ggml_free(c);
    }
    {   // no kernel made: a speedup to be had is told loudly, a choice is not
        ggml_context * c = ggml_init({ 1 << 20, nullptr, true });
        ggml_cuda_fuse_miss_fork m(ggml_new_graph(c));
        m.sized["a: two formats"].n = 4;
        m.sized["b: by choice: slower"].n = 1;
        const auto l = m.lines_sized(7);
        const bool ok = l.size() == 2 && l[0].rfind("MISSED SPEEDUP: CUDA7: 4 x a: two formats", 0) == 0 && l[1].rfind("no fused kernel: CUDA7: 1 x b", 0) == 0;
        printf("  %-62s %s\n", "a kernel nobody made is a missed speedup", ok ? "OK" : "FAILED");
        bad += !ok;
        ggml_free(c);
    }
    {   // the time of kernels that could have been one: twice matmul, scale and sigmoid (10 + 2 + 2 us), and a matmul nobody continues (20 us)
        ggml_context * c = ggml_init({ 1 << 20, nullptr, true });
        ggml_cgraph * g = ggml_new_graph(c);
        ggml_tensor * y = vec(c);
        for (int i = 0; i < 2; i++) { ggml_build_forward_expand(g, ggml_sigmoid(c, ggml_scale(c, ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 64, 64), y), 2.0f))); }
        ggml_build_forward_expand(g, ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 64, 64), y));
        const auto share = [&](bool fused, const char * none, int copies) {
            std::vector<ggml_cuda_chain_launch_fork> l;
            for (int i = 0; i < ggml_graph_n_nodes(g); i++) { const ggml_op op = ggml_graph_node(g, i)->op; l.push_back({ i, !fused, op != GGML_OP_MUL_MAT ? 2.0 : i + 1 == ggml_graph_n_nodes(g) ? 20.0 : 10.0 }); }
            ggml_cuda_chain_share_fork s, one(g, l, [&](const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return none; });
            s.add(one, copies);
            return s;
        };
        const auto s = share(false, nullptr, 3);
        ggml_cuda_chain_book_fork b;
        b.called(0, g);
        const bool due = b.due(0, g), early = b.time_to_judge();
        const int  known = b.known_percent();
        b.timed(0, g, share(false, nullptr, 1));
        for (int i = 0; i < 7; i++) { b.called(0, g); }
        const bool ok = s.chains.size() == 1 && s.chains.begin()->first == "MUL_MAT+SCALE+SIGMOID" && (int) (10 * s.share() + 0.5) == 583 && s.total == 144 &&
            share(true, nullptr, 1).share() == 0 && share(false, "by choice: slower", 1).share() == 0 && share(false, "a format", 1).share() > 40 &&
            due && !early && known == 0 && !b.due(0, g) && b.time_to_look() && b.known_percent() == 100 && b.time_to_judge() && b.all(0, true).total == 8 * 48 && b.all(0, false).total == 0;
        std::vector<ggml_cuda_chain_launch_fork> l;   // the same graph: one run of three kinds, twice, 14 us each, 4 of them to gain; its parts are not told apart from it
        for (int i = 0; i < ggml_graph_n_nodes(g); i++) { l.push_back({ i, true, ggml_graph_node(g, i)->op == GGML_OP_MUL_MAT ? 10.0 : 2.0, { i } }); }
        ggml_cuda_chain_table_fork t;
        t.add(ggml_cuda_chain_table_fork(g, l), 5);
        const auto r = t.longest_runs();
        const bool table = r.size() == 1 && r[0].first == "MUL_MAT > SCALE > SIGMOID" && r[0].second.n == 10 && r[0].second.us == 140 && r[0].second.gain == 40;
        for (auto & e : l) { if (ggml_graph_node(g, e.first)->op == GGML_OP_SCALE) { e.us = 8; } }   // two starts of 2 us and 2 x 512 bytes at 256 bytes/us: 8 us of the 10 beside the matmul
        const auto w = ggml_cuda_chain_table_fork(g, l).longest_runs();
        const bool gain = w.size() == 1 && w[0].second.us == 40 && w[0].second.gain == 16;
        printf("  %-62s %s\n", "what one kernel for a run would save", gain ? "OK" : "FAILED");
        bad += !gain;
        printf("  %-62s %s\n", "the longest runs of kernels, their calls and time", table ? "OK" : "FAILED");
        bad += !table;
        printf("  %-62s %s\n", "the share of chains that run as several kernels", ok ? "OK" : ("FAILED: " + s.line(0, "test")).c_str());
        bad += !ok;
        ggml_free(c);
    }
    {   // a gate goes right before its product; with its reshape; two gates of one product end; the matmul at the front keeps its bias, a norm its reshape and weight
        ggml_context * c = ggml_init({ 1 << 20, nullptr, true });
        const auto order = [&](ggml_tensor * out) {
            ggml_cgraph * g = ggml_new_graph(c);
            ggml_build_forward_expand(g, out);
            ggml_cuda_sink_gates_fork(g);
            std::string s;
            for (int i = 0; i < ggml_graph_n_nodes(g); i++) { s += std::string(i ? " " : "") + ggml_op_desc(ggml_graph_node(g, i)); }
            return s;
        };
        ggml_tensor * y = vec(c), * w = ggml_new_tensor_1d(c, F, 64);
        const std::string one = order(ggml_mul(c, ggml_sigmoid(c, ggml_sqr(c, y)), ggml_mul(c, ggml_rms_norm(c, y, 1e-6f), w)));
        const std::string two = order(ggml_mul(c, ggml_reshape_3d(c, ggml_sigmoid(c, ggml_sqr(c, y)), 16, 4, 4), ggml_sin(c, ggml_reshape_3d(c, y, 16, 4, 4))));
        const std::string both = order(ggml_mul(c, ggml_sigmoid(c, ggml_sqr(c, y)), ggml_silu(c, ggml_sin(c, y))));
        ggml_tensor * mm = ggml_mul_mat(c, ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 64, 64), y), * b = ggml_add(c, mm, w), * n = ggml_rms_norm(c, ggml_reshape_3d(c, y, 16, 4, 4), 1e-6f), * r = ggml_reshape_2d(c, n, 64, 4), * p = ggml_mul(c, r, w);
        const size_t bias = ggml_cuda_lead_fork(mm, { b, n }, {}, { mm, b, n }), groups = ggml_cuda_lead_fork(n, { r, p, mm }, {}, { n, r, p, mm });
        const bool ok = one == "SQR RMS_NORM MUL SIGMOID MUL" && two == "SQR RESHAPE SIN SIGMOID RESHAPE MUL" && both.size() == strlen("SQR SIGMOID SIN SILU MUL") && bias == 1 && groups == 2;
        printf("  %-62s %s\n", "gates go to their products", ok ? "OK" : ("FAILED: " + one + " | " + two + " | " + both).c_str());
        bad += !ok;
        ggml_free(c);
    }
    printf("%s\n", bad ? "missed fusions: FAILED" : "missed fusions: all passed");
    return bad != 0;
}
