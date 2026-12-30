// The attention of a pass: calculated per type against recorded passes, and the types and faults read from a graph's nodes. CPU, no model
#include "../src/llama-atthook-fork.h"
#include "../src/llama-passwalk-fork.h"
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
    std::vector<att_node> g = { { ATT_SELECT, 78 }, { ATT_JOINED, 28 }, { ATT_SCORE, 21 } };
    g[0].ns_query = g[1].ns_query = 1106.0; g[0].ns_cell = g[1].ns_cell = 11.49; g[0].ns_picked = 55095.0; g[2].ns_query = 59.0; g[2].ns_cell = 2.14;
    replay("full and window layers", m, mimo, 0.02);
    g[1].other = 1.0;
    replay("selection, second visits, scoring", g, glm54, 0.03);
    const att_card c;
    std::vector<att_node> k = { { ATT_SELECT, 11 }, { ATT_SCORE, 11 } }, f = { { ATT_FULL, 10 } };
    k[0].ns_query = 1111.0; k[0].ns_cell = 11.36; k[0].ns_picked = 87663.0; k[1].ns_query = 177.0; k[1].ns_cell = 0.554;
    f[0].heads = 32; f[0].ns_query = 130.0; f[0].ns_cell = 1.012;
    whole("full and window, 48 layers", m, 48, { { 128, 512, 3824, 2038 }, { 512, 512, 3699, 2017 }, { 1024, 512, 3696, 2018 }, { 1024, 2048, 5027, 4990 }, { 2048, 512, 3705, 2039 }, { 3072, 512, 3714, 2091 }, { 4096, 512, 3707, 2100 }, { 4096, 2048, 5176, 5138 }, { 4608, 512, 3705, 2100 }, { 5120, 512, 3689, 2109 }, { 6144, 512, 3688, 2123 }, { 8192, 512, 3685, 2144 }, { 8192, 2048, 5390, 5354 }, { 10240, 512, 3684, 2189 }, { 11776, 512, 3688, 2213 } }, 0.05, 0);
    whole("selection and second visits", g, 106, { { 128, 512, 12855, 8530 }, { 512, 512, 12828, 8695 }, { 1024, 512, 12845, 9052 }, { 1024, 2048, 25559, 25488 }, { 2048, 512, 12956, 9816 }, { 3072, 512, 13169, 10573 }, { 4096, 512, 13419, 11112 }, { 4096, 2048, 32504, 32431 }, { 4608, 512, 13400, 11219 }, { 5120, 512, 13511, 11334 }, { 6144, 512, 13617, 11529 }, { 8192, 512, 13841, 11934 }, { 8192, 2048, 35459, 35383 }, { 10240, 512, 14797, 12394 }, { 11776, 512, 15061, 12710 } }, 0.10, 4096);   // its uploads grow once the KV takes room from the experts: not part of this
    whole("selection and recurrent", k, 45, { { 128, 512, 4640, 2782 }, { 512, 512, 4638, 2791 }, { 1024, 512, 4641, 2827 }, { 1024, 2048, 7311, 7267 }, { 2048, 512, 4641, 2925 }, { 3072, 512, 4644, 3003 }, { 4096, 512, 4643, 3069 }, { 4096, 2048, 8136, 8091 }, { 4608, 512, 4644, 3115 }, { 5120, 512, 4644, 3153 }, { 6144, 512, 4648, 3241 }, { 8192, 512, 4658, 3251 }, { 8192, 2048, 8762, 8717 }, { 10240, 512, 4660, 3262 }, { 11776, 512, 4656, 3277 } }, 0.05, 0);
    whole("full and recurrent", f, 40, { { 128, 512, 349, 335 }, { 512, 512, 350, 336 }, { 1024, 512, 355, 342 }, { 1024, 2048, 1068, 1035 }, { 2048, 512, 362, 348 }, { 3072, 512, 369, 355 }, { 4096, 512, 377, 364 }, { 4096, 2048, 1130, 1099 }, { 4608, 512, 381, 367 }, { 5120, 512, 383, 370 }, { 6144, 512, 392, 378 }, { 8192, 512, 404, 390 }, { 8192, 2048, 1219, 1188 }, { 10240, 512, 419, 405 }, { 11776, 512, 429, 416 } }, 0.05, 0);
    // each type alone: what turns flat stays flat, what rises keeps rising
    const auto at = [&](att_type t, int64_t p) { att_node a; a.type = t; a.n = 1; a.ns_cell = 1.0; a.ns_picked = 5000.0; a.other = t == ATT_JOINED ? 1.0 : 0.0; return att_node_ns(c, a, p, 512); };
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
    const auto att = [&](ggml_tensor * k, int64_t t, int bound, int il) {
        ggml_tensor * a = ggml_flash_attn_ext(x, ggml_new_tensor_3d(x, GGML_TYPE_F32, 64, t, 64), k, k, ggml_new_tensor_2d(x, GGML_TYPE_F16, k->ne[1], t), 1.0f, 0.0f, 0.0f);
        if (bound) { ggml_flash_attn_ext_set_n_kv_max(a, bound); }
        ggml_format_name(a, "att-%d", il); ggml_build_forward_expand(g, a);
    };
    for (int il = 0; il < 12; ++il) {   // full and window layers take turns, every fourth selects, two read another cache too
        if (il >= 10)         { att(ggml_concat(x, kv(big, N, 0), kv(ring, 768, 0), 1), T, 0, il); }
        else if (il % 4 == 3) { att(kv(big, N, 0), T, 2048, il); }
        else if (il % 2)      { for (int b = 0; b < 2; ++b) { att(ggml_concat(x, kv(ring, 256, 0), kv(ring, 256, 512), 1), T / 2, 0, il); } }
        else                  { att(kv(big, N, 0), T, 0, il); }
    }
    ggml_tensor * w = ggml_new_tensor_2d(x, GGML_TYPE_F32, 4, T);
    ggml_build_forward_expand(g, ggml_lightning_indexer(x, ggml_new_tensor_3d(x, GGML_TYPE_F32, 64, 4, T), ggml_new_tensor_3d(x, GGML_TYPE_F16, 64, 1, N), w, ggml_new_tensor_2d(x, GGML_TYPE_F16, N, T)));
    int n[5] = {};
    for (const auto & s : att_read_graph(g, T, N, [](int il) { return il % 2 == 1; })) {
        n[s.node.type] += s.node.n;
        assert(att_deviation(att_card(), s, N - T, T, 128, 256).empty());
        printf("type %d: %d calls, %lld cells, block %lld, other %.2f\n", s.node.type, s.node.n, (long long) s.cells, (long long) s.node.block, s.node.other);
        if (s.node.type == ATT_WINDOW) { assert(s.node.block == 256 && s.cells == 512); }
        if (s.node.type == ATT_JOINED) { assert(s.node.other == 1.0); }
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
    {   // attention nodes without a layer in their name: the cache says it, through views and joins
        ggml_cgraph * h = ggml_new_graph(x);
        for (int il = 0; il < 4; ++il) {
            ggml_tensor * c = ggml_new_tensor_3d(x, GGML_TYPE_F16, 64, 4096, 4); ggml_format_name(c, "cache_k_l%d", il);
            ggml_tensor * k = il % 2 ? ggml_concat(x, kv(c, 256, 0), kv(c, 256, 512), 1) : kv(c, N, 0);
            ggml_build_forward_expand(h, ggml_flash_attn_ext(x, ggml_new_tensor_3d(x, GGML_TYPE_F32, 64, T, 64), k, k, ggml_new_tensor_2d(x, GGML_TYPE_F16, k->ne[1], T), 1.0f, 0.0f, 0.0f));
        }
        int f = 0, w = 0;
        for (const auto & s : att_read_graph(h, T, N, [](int il) { return il >= 0 && il % 2 == 1; })) { (s.node.type == ATT_WINDOW ? w : f) += s.node.n; }
        printf("nodes without names: %d full, %d window\n", f, w);
        assert(f == 2 && w == 2);
    }
    ggml_free(x);
}
// recorded passes on one card, walked layer by layer: position, tokens, ms taken, each layer visit's compute in ms
struct walk_rec { int pos, n; double took; std::vector<double> comp; };
static void walk_check(const char * name, const std::vector<walk_rec> & R, int dense, double upload, int entries, double most) {
    for (const auto & r : R) {
        std::vector<lay_us> l;
        for (size_t i = 0; i < r.comp.size(); ++i) { l.push_back({ (int) i < dense ? 0.0 : upload, r.comp[i] }); }
        const auto w = pass_walk(l, entries);
        printf("%s, %d tokens at %d: walked %.0f ms (%.0f of it waiting), took %.0f, %+.1f %%\n", name, r.n, r.pos, w.us, w.wait, r.took, 100.0 * (w.us / r.took - 1.0));
        assert(std::fabs(w.us / r.took - 1.0) < most);
    }
}
static void test_walk() {
    // equal layers: nothing is lost; the same sums in uneven layers wait; one buffer: upload and compute take turns
    const std::vector<lay_us> even(40, { 100.0, 100.0 });
    std::vector<lay_us> uneven; for (int i = 0; i < 40; ++i) { uneven.push_back({ 100.0, i / 10 % 2 ? 150.0 : 50.0 }); }
    assert(pass_walk(even, 2).wait <= 100.0 + 1e-6);
    assert(pass_walk(uneven, 2).wait > 900.0);
    assert(std::fabs(pass_walk(even, 1).us - 8000.0) < 1e-6);
    assert(pass_walk({}, 2).us == 0.0);
    walk_check("three buffers", {
        { 0, 512, 4640, { 37, 32, 65, 65, 65, 63, 69, 64, 66, 64, 67, 66, 66, 67, 67, 66, 67, 65, 64, 65, 65, 66, 66, 66, 49, 66, 64, 65, 50, 50, 81, 50, 66, 62, 66, 66, 68, 66, 61, 57, 55, 55, 55, 57, 48 } },
        { 4096, 512, 4642, { 65, 32, 64, 64, 91, 63, 68, 65, 94, 64, 68, 65, 95, 66, 66, 67, 92, 66, 65, 67, 92, 66, 66, 65, 77, 65, 64, 65, 78, 50, 82, 50, 94, 64, 67, 66, 93, 65, 62, 56, 84, 55, 55, 57, 49 } },
        { 4096, 2048, 8135, { 258, 119, 162, 148, 266, 144, 167, 151, 269, 148, 156, 156, 270, 156, 151, 165, 271, 159, 154, 166, 275, 161, 157, 166, 243, 159, 155, 164, 245, 129, 183, 135, 274, 153, 161, 157, 272, 154, 148, 153, 261, 141, 144, 150, 117 } },
        { 11776, 512, 4655, { 81, 32, 65, 64, 109, 63, 68, 66, 111, 65, 67, 65, 110, 67, 66, 67, 109, 67, 67, 67, 110, 66, 66, 66, 94, 66, 65, 66, 94, 50, 83, 51, 111, 65, 67, 66, 111, 66, 62, 57, 100, 55, 55, 56, 49 } },
    }, 3, 107.8, 3, 0.02);
    // repeated layers upload once per visit; 126 ms a visit is what its uploads took, the link alone would need 99
    walk_check("repeated layers", {
        { 0, 512, 12854, { 33, 32, 32, 77, 80, 71, 76, 77, 79, 77, 76, 77, 76, 77, 76, 78, 79, 78, 80, 80, 80, 85, 84, 78, 84, 77, 76, 77, 77, 77, 58, 77, 96, 80, 20, 100, 77, 100, 34, 79, 91, 86, 72, 77, 79, 86, 79, 87, 85, 78, 77, 77, 84, 84, 82, 82, 80, 79, 81, 80, 82, 86, 80, 101, 80, 100, 79, 87, 110, 79, 82, 80, 87, 82, 89, 90, 79, 81, 80, 88, 91, 79, 76, 85, 83, 84, 84, 84, 77, 80, 87, 85, 77, 77, 63, 86, 100, 77, 40, 80, 86, 102, 34, 86, 77, 76 } },
        { 4096, 512, 13399, { 63, 57, 57, 100, 104, 100, 101, 101, 103, 101, 105, 102, 102, 100, 100, 108, 102, 103, 103, 104, 108, 110, 108, 103, 107, 108, 99, 102, 101, 101, 87, 101, 121, 104, 44, 130, 102, 124, 58, 104, 121, 108, 97, 102, 103, 114, 102, 110, 109, 102, 105, 101, 108, 110, 109, 113, 108, 108, 109, 108, 112, 114, 111, 130, 109, 135, 108, 116, 140, 108, 116, 107, 116, 111, 117, 122, 108, 110, 110, 117, 124, 107, 99, 108, 108, 114, 106, 109, 101, 105, 114, 110, 102, 101, 86, 113, 124, 102, 64, 104, 113, 126, 59, 109, 102, 101 } },
        { 4096, 2048, 32503, { 251, 223, 223, 279, 303, 280, 278, 280, 281, 276, 301, 285, 282, 276, 274, 313, 285, 280, 287, 288, 314, 296, 293, 283, 291, 311, 270, 280, 283, 278, 271, 283, 322, 287, 174, 350, 282, 327, 189, 284, 344, 294, 257, 280, 284, 319, 283, 294, 292, 281, 307, 281, 289, 299, 352, 375, 346, 345, 352, 347, 376, 375, 352, 389, 351, 418, 350, 363, 404, 352, 380, 349, 362, 357, 362, 393, 350, 351, 350, 361, 394, 343, 280, 295, 293, 324, 289, 297, 282, 289, 317, 297, 282, 283, 252, 322, 325, 283, 211, 287, 322, 326, 189, 310, 280, 278 } },
        { 11776, 512, 15086, { 71, 57, 57, 102, 106, 109, 101, 102, 103, 101, 113, 102, 102, 100, 100, 115, 103, 103, 104, 103, 117, 111, 107, 103, 110, 116, 99, 102, 103, 101, 96, 102, 121, 104, 44, 137, 101, 123, 58, 103, 127, 109, 97, 101, 102, 123, 103, 109, 109, 102, 115, 101, 108, 111, 159, 171, 159, 158, 160, 159, 173, 164, 161, 181, 159, 193, 158, 166, 188, 158, 172, 160, 165, 162, 166, 181, 159, 160, 160, 168, 182, 158, 102, 108, 109, 123, 108, 110, 102, 105, 120, 110, 101, 102, 87, 122, 123, 100, 64, 105, 123, 126, 59, 111, 100, 100 } },
    }, 3, 126.0, 2, 0.06);
}
// GLM 5.4, 512 tokens at 4,096 on one card: 103 layer visits upload 99.3 ms each, the stream has 460 blocks for 256 experts. Recorded: 1 part 13.4 s with 2.2 to 2.5 s
// of waiting, 8 parts 13.1 s with 0.4 s
static void test_parts() {
    std::vector<lay_us> l(3, { 0.0, 108.0 });
    l.resize(106, { 99.3, 105.0 });
    double w = 0.0;
    const double one = parts_walk_us(l, 1, 256, { 460 }, 0.0, &w);
    printf("1 part: %.0f ms, waiting %.0f (took 13399, 2287)\n", one, w);
    assert(std::fabs(one / 13399.0 - 1.0) < 0.03 && w > 1900.0 && w < 2600.0);
    const double eight = parts_walk_us(l, 8, 256, { 460 }, 2.3, &w);
    printf("8 parts: %.0f ms, waiting %.0f (took 13109, 442)\n", eight, w);
    assert(std::fabs(eight / 13109.0 - 1.0) < 0.06 && w < 442.0);
    assert(parts_walk_us(l, 1, 256, { 200 }, 0.0) < 0.0 && parts_walk_us(l, 2, 256, { 200 }, 0.0) > 0.0);   // less room than a layer: only in parts
    assert(std::fabs(parts_walk_us(l, 1, 256, { 100000 }, 0.0) - pass_walk(l, 1000).us) < 1.0);          // endless room: as the walk by layers
    double at = 0.0;
    const auto time = [&](double more) { return [&, more](int n) { return parts_walk_us(l, n, 256, { 460 }, more, &at); }; };
    int seen = 0;
    const auto stop = [&](int n) { seen = n; return at < 0.01 * one; };
    const int n = parts_pick(256, time(2.3), stop);
    printf("at 2.3 ms a further part: %d parts, looked at 1 to %d\n", n, seen);
    assert(n == 2);
    assert(parts_pick(256, time(60.0), [](int) { return false; }) == 1);      // a dear part: whole layers
    std::vector<lay_us> slow(106, { 99.3, 300.0 });                           // computing is the limit: nothing to win
    assert(parts_pick(256, [&](int k) { return parts_walk_us(slow, k, 256, { 520 }, 2.3); }, [](int) { return false; }) == 1);
    assert(parts_pick(384, [&](int k) { return parts_walk_us(l, k, 384, { 20 }, 0.0); }, [](int) { return false; }) >= 20);   // a small card: as many as it takes, no list, no cap
}
int main() {
    test_parts();
    test_walk();
    test_cost();
    test_graph();
    puts("ok");
}
