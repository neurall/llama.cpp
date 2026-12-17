// fork: a split's identity must not depend on where a backend's graph_optimize put its nodes (ggml/src/ggml-splithead-fork.h).
// The bug class (2026-12-17, NaN logits on Qwen3.8 at 8 GB, release b18685): the cstream hook named a split by its first node; a CUDA reorder moved a view in
// front, the hook found no marker and queued no wait for the layer's expert uploads.
//  1. fuzz: random dependency-keeping reorders of a cstream-shaped split. The marker search finds the marker in every one; the old rule (the first node's
//     name) misses it in some, so this test fails on the old rule. keep_head puts the cut node back first and the order stays legal.
//  2. a node that is gone: keep_head reports it and changes nothing.
//  3. source check: no scheduler or hook code names a split by its graph's first node again.
#include "../ggml/src/ggml-splithead-fork.h"
#include "../ggml/src/ggml-impl.h"
#include "../src/llama-csmarker-fork.h"   // struct ggml_cgraph: the test reorders nodes as a backend does

#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c) && g_fail++ < 8) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

// the nodes of g a node depends on (its sources and the source of a view), only those that are nodes of g
static std::vector<int> deps_of(ggml_cgraph * g, int i, const std::unordered_map<const ggml_tensor *, int> & idx) {
    std::vector<int> d;
    const ggml_tensor * t = ggml_graph_node(g, i);
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (t->src[s]) { auto it = idx.find(t->src[s]); if (it != idx.end()) { d.push_back(it->second); } }
    }
    if (t->view_src) { auto it = idx.find(t->view_src); if (it != idx.end()) { d.push_back(it->second); } }
    return d;
}

// every node after the nodes it depends on (deps: per original index, orig: the original order)
static bool order_legal(ggml_tensor ** nodes, int n, const std::vector<std::vector<int>> & deps, const std::vector<ggml_tensor *> & orig) {
    std::unordered_map<const ggml_tensor *, int> pos;
    for (int i = 0; i < n; ++i) { pos[nodes[i]] = i; }
    for (int i = 0; i < n; ++i) {
        for (int d : deps[(size_t) i]) {
            if (pos[orig[(size_t) d]] > pos[orig[(size_t) i]]) { return false; }
        }
    }
    return true;
}

static void test_fuzz() {
    ggml_init_params ip = { 16u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int n_embd = 64, n_exp = 8, n_used = 2, n_tok = 4;
    // a cstream layer split as the graph builds it: the table read starts it, then the router views, the three expert matmuls, the weighted sum
    ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_exp);   // leaves: the cut node depends on nothing inside its split
    ggml_tensor * ids   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * ids1  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_used * n_tok);
    ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
    ggml_tensor * wts   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tok);
    ggml_tensor * up    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_embd, n_exp);
    ggml_tensor * gate  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_embd, n_exp);
    ggml_tensor * down  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_embd, n_exp);
    ggml_tensor * slots = ggml_get_rows(ctx, table, ids1);
    ggml_set_name(slots, "ffn_moe_cs_slots-7");
    ggml_tensor * sid   = ggml_view_2d(ctx, ids, n_used, n_tok, ids->nb[1], 0);   // views of leaves: what the CUDA hoist moved to the front
    ggml_tensor * x     = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tok);
    ggml_tensor * a     = ggml_mul_mat_id(ctx, up, x, sid);
    ggml_tensor * b     = ggml_mul_mat_id(ctx, gate, x, sid);
    ggml_tensor * h     = ggml_mul(ctx, a, ggml_silu(ctx, b));
    ggml_tensor * o     = ggml_mul_mat_id(ctx, down, h, sid);
    ggml_tensor * y     = ggml_mul(ctx, o, ggml_view_3d(ctx, wts, 1, n_used, n_tok, wts->nb[1], wts->nb[2], 0));
    ggml_tensor * out   = ggml_add(ctx, y, ggml_cont(ctx, ggml_view_3d(ctx, slots, 1, n_used, n_tok, slots->nb[1] * n_used / n_used, slots->nb[1] * n_used, 0)));
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, slots);   // the cut node first, as the scheduler cuts there
    ggml_build_forward_expand(g, out);
    const int n = ggml_graph_n_nodes(g);
    CHECK(n >= 6 && ggml_graph_node(g, 0) == slots, "graph: %d nodes, first %s", n, n ? ggml_get_name(ggml_graph_node(g, 0)) : "-");

    std::unordered_map<const ggml_tensor *, int> idx;
    for (int i = 0; i < n; ++i) { idx[ggml_graph_node(g, i)] = i; }
    std::vector<std::vector<int>> users(n), deps(n);
    std::vector<int> indeg0(n, 0);
    for (int i = 0; i < n; ++i) { deps[(size_t) i] = deps_of(g, i, idx); for (int d : deps[(size_t) i]) { users[d].push_back(i); indeg0[i]++; } }
    std::vector<ggml_tensor *> orig(n);
    for (int i = 0; i < n; ++i) { orig[i] = ggml_graph_node(g, i); }

    std::mt19937 rng(1217);
    int old_rule_missed = 0, moved = 0;
    for (int iter = 0; iter < 5000; ++iter) {
        // a random dependency-keeping order (Kahn's algorithm with a random ready node)
        std::vector<int> indeg = indeg0, ready, perm;
        for (int i = 0; i < n; ++i) { if (indeg[i] == 0) { ready.push_back(i); } }
        while (!ready.empty()) {
            const size_t r = rng() % ready.size();
            const int v = ready[r]; ready.erase(ready.begin() + (long) r); perm.push_back(v);
            for (int u : users[v]) { if (--indeg[u] == 0) { ready.push_back(u); } }
        }
        CHECK((int) perm.size() == n, "the order lost nodes");
        for (int i = 0; i < n; ++i) { g->nodes[i] = orig[(size_t) perm[(size_t) i]]; }

        // the rule: the marker is found wherever it sits
        CHECK(ggml_split_marker_fork(g, "ffn_moe_cs_slots-") == slots, "iter %d: marker not found", iter);
        // the old rule (the first node's name) misses it whenever something went in front
        old_rule_missed += strncmp(ggml_get_name(ggml_graph_node(g, 0)), "ffn_moe_cs_slots-", 17) != 0;

        // the scheduler's put-back: the cut node first again, the order still legal, the others in their relative order
        std::vector<ggml_tensor *> rest;
        for (int i = 0; i < n; ++i) { if (g->nodes[i] != slots) { rest.push_back(g->nodes[i]); } }
        const int r = ggml_split_keep_head_fork(g->nodes, n, slots);
        moved += r == 1;
        CHECK(r >= 0, "iter %d: keep_head %d", iter, r);
        CHECK(g->nodes[0] == slots, "iter %d: head not first", iter);
        CHECK(order_legal(g->nodes, n, deps, orig), "iter %d: order broken by the put-back", iter);
        for (int i = 1; i < n; ++i) { CHECK(g->nodes[i] == rest[(size_t) i - 1], "iter %d: node %d out of its order", iter, i); }
    }
    CHECK(old_rule_missed > 0, "the fuzz never moved the marker: it cannot show the bug class");
    CHECK(moved == old_rule_missed, "put-backs %d vs moved markers %d", moved, old_rule_missed);
    printf("fuzz: 5000 orders, the first-node rule missed the marker in %d, the marker search in 0, put back %d times\n", old_rule_missed, moved);

    // a head that is not in the split: reported, nothing changed
    for (int i = 0; i < n; ++i) { g->nodes[i] = orig[(size_t) i]; }
    CHECK(ggml_split_keep_head_fork(g->nodes + 1, n - 1, slots) == -1, "a missing head is not reported");
    CHECK(g->nodes[1] == orig[1], "a missing head changed the order");
    CHECK(ggml_split_keep_head_fork(g->nodes, n, nullptr) == 0, "no head");
    CHECK(ggml_split_marker_fork(g, "ffn_moe_cs_rel-") == nullptr, "a marker that is not there");
    // exact names only: a node derived from a marker in another split is no marker (a prefix match took it)
    {
        struct nm { const char * name; bool ok; };
        const nm cases[] = {
            { "ffn_moe_cs_slots-7", true }, { "ffn_moe_cs_slots-12-s3", true }, { "ffn_moe_cs_slots-7 (view)", false },
            { "ffn_moe_cs_slots-7 (reshaped)", false }, { "ffn_moe_cs_slots-", false }, { "ffn_moe_cs_slots-7-s", false },
            { "ffn_moe_cs_slots-7-x2", false }, { "ffn_moe_cs_slots-7-s3-s4", false }, { "ffn_moe_cs_rel-7", false },
        };
        for (const nm & c : cases) {
            CHECK(ggml_split_marker_name_fork(c.name, "ffn_moe_cs_slots-") == c.ok, "marker name %s", c.name);
        }
        for (int i = 0; i < n; ++i) { g->nodes[i] = orig[(size_t) i]; }
        ggml_set_name(slots, "ffn_moe_cs_slots-7 (view)");
        CHECK(ggml_split_marker_fork(g, "ffn_moe_cs_slots-") == nullptr, "a derived name was taken for the marker");
        ggml_set_name(slots, "ffn_moe_cs_slots-7");
    }
    ggml_free(ctx);
}

// no scheduler or hook code names a split by its graph's first node again: the scheduler reads split->head (set once, where the split's view is made), the
// hook ggml_split_marker_fork
static void test_source() {
    std::string root = __FILE__;
    root = root.substr(0, root.find_last_of("/\\"));
    root = root.substr(0, root.find_last_of("/\\"));
    struct rule { const char * file; const char * pat; int allowed; };
    const rule rules[] = {
        { "/ggml/src/ggml-backend.cpp",        "nodes[0]",              1 },   // split->head = split->graph.nodes[0], at the view
        { "/src/llama-moecache-fork.cpp",      "ggml_graph_node(g, 0)", 0 },
        { "/src/llama-moecache-fork.cpp",      "nodes[0]",              0 },
    };
    for (const rule & r : rules) {
        std::ifstream f(root + r.file);
        if (!f) { printf("source check: %s not found, skipped (tests run outside the tree)\n", r.file); continue; }
        std::stringstream ss; ss << f.rdbuf(); const std::string s = ss.str();
        int cnt = 0;
        for (size_t p = s.find(r.pat); p != std::string::npos; p = s.find(r.pat, p + 1)) { cnt++; }
        CHECK(cnt == r.allowed, "%s: %d uses of %s, %d allowed: name a split by split->head or ggml_split_marker_fork (ggml-splithead-fork.h)", r.file, cnt, r.pat, r.allowed);
    }
}

// the cstream marker verdict: a marker that matches no layer or no shadow of it is a miss (wait for everything pending), never a skipped wait
static void test_marker_verdict() {
    CHECK(cs_marker_check(7, 48, 3, -1, 0, -1)  == CS_MARKER_LAYER, "own layer");
    CHECK(cs_marker_check(7, 48, 3, 2, 4, 7)    == CS_MARKER_SHADOW, "its shadow");
    CHECK(cs_marker_check(7, 48, -1, -1, 0, -1) == CS_MARKER_NOT_STREAMED, "a layer the stream does not serve");
    CHECK(cs_marker_check(48, 48, 0, -1, 0, -1) == CS_MARKER_MISS, "layer past the map");
    CHECK(cs_marker_check(-1, 48, 0, -1, 0, -1) == CS_MARKER_MISS, "negative layer (a name that did not parse)");
    CHECK(cs_marker_check(7, 48, 3, 5, 4, -1)   == CS_MARKER_MISS, "shadow index past the shadows built");
    CHECK(cs_marker_check(7, 48, 3, 2, 4, 9)    == CS_MARKER_MISS, "a shadow of another layer");
}

int main() {
    test_fuzz();
    test_marker_verdict();
    test_source();
    if (g_fail) { fprintf(stderr, "test-splithead-fork: %d failed\n", g_fail); return 1; }
    printf("test-splithead-fork: OK\n");
    return 0;
}
