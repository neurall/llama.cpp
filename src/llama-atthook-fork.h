#pragma once
// The attention types of a built graph, read from its nodes: every attention and every scoring of cells is one of two operations, whichever model built it.
#include "llama-attcost-fork.h"
#include "ggml.h"
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <utility>

struct att_seen {
    att_node node;
    int64_t  queries = 0;   // of all its calls together
    int64_t  cells   = 0;   // the most cells one call reads now
    bool     picks_unbounded = false;   // its mask keeps picked cells only and the call was not told how many: it reads every cell
};
// the layer an attention belongs to: the number its name ends with, else the one in the name of the cache it reads (cache_k_l7): a model that builds its attention itself need not name the
// node (Hy 4.1: its 30 window layers were taken for layers that see everything). -1: neither
static inline int att_layer_of(const ggml_tensor * t, const ggml_tensor * cache) {
    const char * d = strrchr(t->name, '-');
    if (d && d[1] >= '0' && d[1] <= '9') { return atoi(d + 1); }
    for (d = cache ? strstr(cache->name, "_l") : nullptr; d; d = strstr(d + 2, "_l")) { if (d[2] >= '0' && d[2] <= '9') { return atoi(d + 2); } }
    return -1;
}
// the caches a K is made of and the cells of each: through views, casts and joins along the cells
static inline void att_caches(const ggml_tensor * k, int64_t cells, std::vector<std::pair<const ggml_tensor *, int64_t>> & out) {
    for (;;) {
        if (k->op == GGML_OP_CONCAT && k->src[0]->ne[0] == k->ne[0]) {
            const int dim = k->src[0]->ne[1] != k->ne[1] ? 1 : 2;
            att_caches(k->src[0], k->src[0]->ne[dim], out);
            att_caches(k->src[1], k->src[1]->ne[dim], out);
            return;
        }
        if (k->view_src) { k = k->view_src; continue; }
        if ((k->op == GGML_OP_CPY || k->op == GGML_OP_CONT || k->op == GGML_OP_DUP || k->op == GGML_OP_PERMUTE || k->op == GGML_OP_RESHAPE || k->op == GGML_OP_VIEW) && k->src[0]) { k = k->src[0]; continue; }
        break;
    }
    for (auto & o : out) { if (o.first == k) { o.second += cells; return; } }
    out.push_back({ k, cells });
}
// window: does a layer see only its last cells. n_tokens: the pass; context: the tokens up to its end
static inline std::vector<att_seen> att_read_graph(ggml_cgraph * g, int64_t n_tokens, int64_t context, const std::function<bool(int)> & window) {
    std::map<std::tuple<int, int64_t, int64_t, int>, att_seen> m;   // type, heads, block, the other cache's quarters of a cell per token
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        const ggml_tensor * t = ggml_graph_node(g, i);
        att_node a;
        int64_t  T = 0, cells = 0;
        bool     loose = false;
        if (t->op == GGML_OP_LIGHTNING_INDEXER) {
            a.type = ATT_SCORE; T = t->ne[1]; cells = t->ne[0]; a.heads = t->src[0]->ne[1]; a.block = 0;
        } else if (t->op == GGML_OP_FLASH_ATTN_EXT) {
            const ggml_tensor * q = t->src[0], * k = t->src[1];
            T = q->ne[1]; cells = k->ne[1]; a.heads = q->ne[2]; a.block = 0;
            std::vector<std::pair<const ggml_tensor *, int64_t>> c;
            att_caches(k, cells, c);
            const int32_t bound = t->op_params[4];
            if (c.size() > 1) { a.other = std::round(4.0 * std::max(c[0].second, c[1].second) / std::max<int64_t>(1, context)) / 4.0; }
            for (const ggml_tensor * u = t->src[3]; u && !loose; u = u->src[0]) { loose = bound <= 0 && u->op == GGML_OP_TOP_K_MASK; }
            if (bound > 0)                         { a.type = ATT_SELECT; }
            else if (c.size() > 1)                 { a.type = ATT_JOINED; }
            else if (window(att_layer_of(t, c.empty() ? nullptr : c[0].first)))      { a.type = ATT_WINDOW; a.block = T; }
        } else { continue; }
        auto & s = m[{ (int) a.type, a.heads, a.type == ATT_WINDOW && T < n_tokens ? 1 : 0, (int) (4.0 * a.other) }];
        if (!s.node.n) { s.node = a; }
        s.node.block = std::max(s.node.block, a.block);
        s.queries += T;
        s.picks_unbounded = s.picks_unbounded || loose;
        s.cells    = std::max(s.cells, cells);
        s.node.n  += 1;
    }
    std::vector<att_seen> o;
    for (auto & [key, s] : m) {   // calls that share a pass (blocks, token ranges of two cards) are one layer's attention
        s.node.n = (int) std::max<int64_t>(1, (s.queries + n_tokens / 2) / std::max<int64_t>(1, n_tokens));
        o.push_back(s);
    }
    return o;
}
// What the graph does against what was calculated for this pass: empty when they agree. n_swa: the window; block: the queries a block of a window layer was calculated with (0: no blocks). The hook confirms, the calculation decides
static inline std::string att_deviation(const att_card & c, const att_seen & a, int64_t p, int64_t T, int64_t n_swa, int64_t block) {
    const long long cells = a.cells;
    if (a.picks_unbounded) { return "a selection without a limit: the call reads all " + std::to_string(cells) + " cells"; }
    if (a.node.type == ATT_WINDOW && block > 0 && T >= 2 * block && a.node.block > block) {
        return "a window layer reads its pass in calls of " + std::to_string((long long) a.node.block) + " queries, calculated in blocks of " + std::to_string((long long) block);
    }
    int64_t most = 0;
    switch (a.node.type) {
        case ATT_FULL: case ATT_SELECT: case ATT_SCORE: case ATT_JOINED: most = a.node.other <= 0.0 ? att_up(c, p + T) : att_up(c, (int64_t) std::ceil(a.node.other * (p + T))) + att_up(c, T + n_swa) + c.stretch; break;
        case ATT_WINDOW: most = att_up(c, n_swa + a.node.block) + 2 * c.stretch; break;
    }
    if (cells <= most) { return ""; }
    return "reads " + std::to_string(cells) + " cells, calculated at most " + std::to_string((long long) most);
}
