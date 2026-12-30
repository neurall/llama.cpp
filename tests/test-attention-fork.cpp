// The attention of a pass: calculated per type against recorded passes, and the types and faults read from a graph's nodes. CPU, no model
#include "../src/llama-atthook-fork.h"
#include <cstdio>
#undef NDEBUG
#include <cassert>
// recorded passes: position, tokens, ms of the attention kernels on one card. The rates come from the passes at 0, 2048 and 8192; every other pass is a prediction
struct rec { int64_t p, T; double ms; };
static void replay(const char * name, const std::vector<att_node> & nodes, const std::vector<rec> & R, double worst_ok) {
    const att_card c; double sum = 0.0, worst = 0.0;
    for (const auto & r : R) { const double e = std::fabs(att_pass_ns(c, nodes, r.p, r.T) / 1e6 / r.ms - 1.0); sum += e; worst = std::max(worst, e); }
    printf("%s: mean error %.2f %%, worst %.2f %%\n", name, 100.0 * sum / R.size(), 100.0 * worst);
    assert(worst < worst_ok);
}
struct rec2 { int64_t p, T; double ms, kernel; };   // the whole pass and what its kernels ran
// whole passes: the uploads and the compute besides attention are taken from the two passes at position 1,024, all others are predicted; then the best cut of a prompt
static void whole(const char * name, const std::vector<att_node> & nodes, int layers, const std::vector<rec2> & R, double worst_ok, int64_t cut) {
    const att_card c; att_pass m; m.layers = layers; double a = 0.0, b = 0.0, worst = 0.0, sum = 0.0;
    for (const auto & r : R) { if (r.p == 1024) { (r.T == 512 ? a : b) = r.kernel * 1e6 - att_pass_ns(c, nodes, r.p, r.T); if (r.T == 512) { m.up_ns = r.ms * 1e6; } } }
    m.tok_ns = (b - a) / 1536; m.fixed_ns = a - 512 * m.tok_ns;
    assert(m.tok_ns > 0.0 && m.fixed_ns > 0.0);
    for (const auto & r : R) { const double e = std::fabs(att_total_ns(c, nodes, m, r.p, r.T) / 1e6 / r.ms - 1.0); sum += e; worst = std::max(worst, e); }
    const int64_t N = 12288;
    const att_plan o = att_pass_plan(c, nodes, m, 0, N, 8192);
    int64_t got = 0; double again = 0.0; std::string s; bool at_cut = false;
    for (int64_t x : o.size) { again += att_total_ns(c, nodes, m, got, x); got += x; at_cut = at_cut || got == cut; s += " " + std::to_string((long long) x); }
    assert(got == N && std::fabs(again / o.ns - 1.0) < 1e-9 && (cut == 0 || at_cut));
    printf("%s: whole passes mean error %.1f %%, worst %.1f %% | %.0f ms uploads, %.0f ms fixed, %.2f ms a token | best passes%s: %.1f s", name, 100.0 * sum / R.size(), 100.0 * worst, m.up_ns / 1e6, m.fixed_ns / 1e6, m.tok_ns / 1e6, s.c_str(), o.ns / 1e9);
    for (int64_t x : { 512, 2048, 4096, 8192 }) {   // never worse than one size all the way
        double u = 0.0;
        for (int64_t q = 0; q < N; q += x) { u += att_total_ns(c, nodes, m, q, std::min(x, N - q)); }
        printf(", all %lld %.1f", (long long) x, u / 1e9);
        assert(o.ns <= u * 1.0001);
    }
    for (const auto & r : R) { printf("%s%lld/%lld %+.1f", &r == &R[0] ? " | " : ", ", (long long) r.p, (long long) r.T, 100.0 * (att_total_ns(c, nodes, m, r.p, r.T) / 1e6 / r.ms - 1.0)); }
    puts("");
    assert(worst < worst_ok);
}
static void test_cost() {
    const std::vector<rec> mimo = { { 0, 512, 50.7 }, { 0, 2048, 231.4 }, { 128, 512, 63.3 }, { 512, 512, 66.8 }, { 1024, 512, 74.0 }, { 1024, 2048, 291.8 }, { 2048, 512, 88.3 }, { 3072, 512, 102.6 }, { 4096, 512, 116.9 }, { 4096, 2048, 442.2 }, { 4608, 512, 124.1 }, { 5120, 512, 131.2 }, { 6144, 512, 145.5 }, { 8192, 512, 174.1 }, { 8192, 2048, 642.2 }, { 10240, 512, 202.7 }, { 11776, 512, 224.2 } };
    const std::vector<rec> glm54 = { { 0, 512, 522.0 }, { 0, 2048, 4767.8 }, { 128, 512, 751.6 }, { 512, 512, 934.3 }, { 1024, 512, 1300.2 }, { 1024, 2048, 7521.0 }, { 2048, 512, 2031.2 }, { 3072, 512, 2763.0 }, { 4096, 512, 3313.0 }, { 4096, 2048, 14360.3 }, { 4608, 512, 3418.4 }, { 5120, 512, 3523.8 }, { 6144, 512, 3734.0 }, { 8192, 512, 4153.8 }, { 8192, 2048, 17408.1 }, { 10240, 512, 4575.7 }, { 11776, 512, 4891.1 } };
    std::vector<att_node> m = { { ATT_FULL, 9 }, { ATT_WINDOW, 39 } };
    m[0].ns_query = m[1].ns_query = 224.467; m[0].ns_cell = 2.673; m[1].ns_cell = 3.724;
    std::vector<att_node> g = { { ATT_SELECT, 78, 4231 }, { ATT_JOINED, 28 }, { ATT_SCORE, 21 } };
    g[0].ns_query = g[1].ns_query = 1106.0; g[0].ns_cell = g[1].ns_cell = 11.49; g[0].ns_picked = 55095.0; g[2].ns_query = 59.0; g[2].ns_cell = 2.14;
    replay("full and window layers", m, mimo, 0.02);
    replay("selection, second visits, scoring", g, glm54, 0.03);
    const att_card c;
    std::vector<att_node> k = { { ATT_SELECT, 11, 7600 }, { ATT_SCORE, 11 } }, f = { { ATT_FULL, 10 } };
    k[0].ns_query = 1111.0; k[0].ns_cell = 11.36; k[0].ns_picked = 87663.0; k[1].ns_query = 177.0; k[1].ns_cell = 0.554;
    f[0].heads = 32; f[0].ns_query = 130.0; f[0].ns_cell = 1.012;
    whole("full and window, 48 layers", m, 48, { { 128, 512, 3824, 2038 }, { 512, 512, 3699, 2017 }, { 1024, 512, 3696, 2018 }, { 1024, 2048, 5027, 4990 }, { 2048, 512, 3705, 2039 }, { 3072, 512, 3714, 2091 }, { 4096, 512, 3707, 2100 }, { 4096, 2048, 5176, 5138 }, { 4608, 512, 3705, 2100 }, { 5120, 512, 3689, 2109 }, { 6144, 512, 3688, 2123 }, { 8192, 512, 3685, 2144 }, { 8192, 2048, 5390, 5354 }, { 10240, 512, 3684, 2189 }, { 11776, 512, 3688, 2213 } }, 0.05, 0);
    whole("selection and second visits", g, 106, { { 128, 512, 12855, 8530 }, { 512, 512, 12828, 8695 }, { 1024, 512, 12845, 9052 }, { 1024, 2048, 25559, 25488 }, { 2048, 512, 12956, 9816 }, { 3072, 512, 13169, 10573 }, { 4096, 512, 13419, 11112 }, { 4096, 2048, 32504, 32431 }, { 4608, 512, 13400, 11219 }, { 5120, 512, 13511, 11334 }, { 6144, 512, 13617, 11529 }, { 8192, 512, 13841, 11934 }, { 8192, 2048, 35459, 35383 }, { 10240, 512, 14797, 12394 }, { 11776, 512, 15061, 12710 } }, 0.10, 4096);   // its uploads grow once the KV takes room from the experts: not part of this
    whole("selection and recurrent", k, 45, { { 128, 512, 4640, 2782 }, { 512, 512, 4638, 2791 }, { 1024, 512, 4641, 2827 }, { 1024, 2048, 7311, 7267 }, { 2048, 512, 4641, 2925 }, { 3072, 512, 4644, 3003 }, { 4096, 512, 4643, 3069 }, { 4096, 2048, 8136, 8091 }, { 4608, 512, 4644, 3115 }, { 5120, 512, 4644, 3153 }, { 6144, 512, 4648, 3241 }, { 8192, 512, 4658, 3251 }, { 8192, 2048, 8762, 8717 }, { 10240, 512, 4660, 3262 }, { 11776, 512, 4656, 3277 } }, 0.05, 0);
    whole("full and recurrent", f, 40, { { 128, 512, 349, 335 }, { 512, 512, 350, 336 }, { 1024, 512, 355, 342 }, { 1024, 2048, 1068, 1035 }, { 2048, 512, 362, 348 }, { 3072, 512, 369, 355 }, { 4096, 512, 377, 364 }, { 4096, 2048, 1130, 1099 }, { 4608, 512, 381, 367 }, { 5120, 512, 383, 370 }, { 6144, 512, 392, 378 }, { 8192, 512, 404, 390 }, { 8192, 2048, 1219, 1188 }, { 10240, 512, 419, 405 }, { 11776, 512, 429, 416 } }, 0.05, 0);
    // each type alone: what turns flat stays flat, what rises keeps rising
    const auto at = [&](att_type t, int64_t p) { att_node a; a.type = t; a.n = 1; a.flat = 4231; a.ns_cell = 1.0; a.ns_picked = 5000.0; return att_node_ns(c, a, p, 512); };
    assert(at(ATT_WINDOW, 1024) == at(ATT_WINDOW, 60000) && at(ATT_SELECT, 5120) == at(ATT_SELECT, 60000) && at(ATT_SELECT, 1024) < at(ATT_SELECT, 3072));
    for (att_type t : { ATT_FULL, ATT_JOINED, ATT_SCORE }) { assert(at(t, 1024) < at(t, 8192) && at(t, 8192) < at(t, 60000)); }
    assert(att_pass_ns(c, {}, 1000, 512) == 0.0);   // recurrent layers only
}
static void test_graph() {
    ggml_context * x = ggml_init({ 1 << 22, nullptr, true });
    const int64_t T = 512, N = 4096;
    ggml_tensor * big = ggml_new_tensor_3d(x, GGML_TYPE_F16, 64, 65536, 4), * ring = ggml_new_tensor_3d(x, GGML_TYPE_F16, 64, 1024, 4);
    const auto kv = [&](ggml_tensor * c, int64_t n, int64_t at) { return ggml_view_3d(x, c, 64, n, 4, c->nb[1], c->nb[2], at * c->nb[1]); };
    ggml_cgraph * g = ggml_new_graph(x);
    const auto att = [&](ggml_tensor * k, int64_t t, int bound, int gate, int il) {
        ggml_tensor * a = ggml_flash_attn_ext(x, ggml_new_tensor_3d(x, GGML_TYPE_F32, 64, t, 64), k, k, ggml_new_tensor_2d(x, GGML_TYPE_F16, k->ne[1], t), 1.0f, 0.0f, 0.0f);
        if (bound) { ggml_flash_attn_ext_set_n_kv_max(a, bound); ggml_flash_attn_ext_set_sparse_min(a, gate); }
        ggml_format_name(a, "att-%d", il); ggml_build_forward_expand(g, a);
    };
    for (int il = 0; il < 12; ++il) {   // full and window layers take turns, every fourth selects, two read another cache too
        if (il >= 10)         { att(ggml_concat(x, kv(big, N, 0), kv(ring, 768, 0), 1), T, 0, 0, il); }
        else if (il % 4 == 3) { att(kv(big, N, 0), T, 2048, 4231, il); }
        else if (il % 2)      { for (int b = 0; b < 2; ++b) { att(ggml_concat(x, kv(ring, 256, 0), kv(ring, 256, 512), 1), T / 2, 0, 0, il); } }
        else                  { att(kv(big, N, 0), T, 0, 0, il); }
    }
    ggml_tensor * w = ggml_new_tensor_2d(x, GGML_TYPE_F32, 4, T);
    ggml_build_forward_expand(g, ggml_lightning_indexer(x, ggml_new_tensor_3d(x, GGML_TYPE_F32, 64, 4, T), ggml_new_tensor_3d(x, GGML_TYPE_F16, 64, 1, N), w, ggml_new_tensor_2d(x, GGML_TYPE_F16, N, T)));
    int n[5] = {};
    for (const auto & s : att_read_graph(g, T, N, [](int il) { return il % 2 == 1; })) {
        n[s.node.type] += s.node.n;
        assert(att_deviation(att_card(), s, N - T, T, 128, 256).empty());
        printf("type %d: %d calls, %lld cells, block %lld, flat %lld, other %.2f\n", s.node.type, s.node.n, (long long) s.cells, (long long) s.node.block, (long long) s.node.flat, s.node.other);
        if (s.node.type == ATT_WINDOW) { assert(s.node.block == 256 && s.cells == 512); }
        if (s.node.type == ATT_JOINED) { assert(s.node.other == 1.0); }
        if (s.node.type == ATT_SELECT) { assert(s.node.flat == 4231); }
    }
    assert(n[ATT_FULL] == 5 && n[ATT_WINDOW] == 3 && n[ATT_SELECT] == 2 && n[ATT_JOINED] == 2 && n[ATT_SCORE] == 1);
    {   // the two faults it is for: a window layer that reads the whole context in blocks, a selection the call was not told about
        att_seen w; w.node.type = ATT_WINDOW; w.node.block = 256; w.cells = 4096; assert(!att_deviation(att_card(), w, N - T, T, 128, 256).empty());
        w.node.block = T; w.cells = T + 256; assert(!att_deviation(att_card(), w, N - T, T, 128, 256).empty() && att_deviation(att_card(), w, N - T, T, 128, 0).empty());   // the whole pass in one call
        ggml_cgraph * h = ggml_new_graph(x); g = h;
        ggml_tensor * k = kv(big, N, 0), * m = ggml_new_tensor_2d(x, GGML_TYPE_F16, N, T); m->op = GGML_OP_TOP_K_MASK;
        ggml_build_forward_expand(h, ggml_flash_attn_ext(x, ggml_new_tensor_3d(x, GGML_TYPE_F32, 64, T, 64), k, k, m, 1.0f, 0.0f, 0.0f));
        const auto r = att_read_graph(h, T, N, [](int) { return false; });
        assert(r.size() == 1 && !att_deviation(att_card(), r[0], N - T, T, 128, 256).empty());
    }
    ggml_free(x);
}
int main() {
    test_cost();
    test_graph();
    puts("ok");
}
