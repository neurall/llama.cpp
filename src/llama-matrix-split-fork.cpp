// fork: matrix split by pass, see llama-matrix-split-fork.h
#include "llama-matrix-split-fork.h"

#include "llama-fork.h"
#include "llama-halves-fork.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-matrix-split-fork.h"   // a graph cut over the cards, its run and its sums: functions, no device

#include <algorithm>
#include <array>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <string_view>

void llama_pool_who_fork(int kind, const char * who);   // llama-moecache-fork.cpp: what the next allocation is for (1 a KV, 2 weights, 0 a graph)

namespace {

struct placed {
    ggml_tensor *              t;      // the model's or the cache's tensor: it stays on its whole place
    ggml_msplit_state          st;     // how it is cut over the cards (the weights' and the KV's rule, asked once when the parts are made)
    std::vector<ggml_tensor *> part;   // per card: its part
    const llama_kv_cache *     kv;     // the cache it belongs to, null: a weight or a recurrent state (all of it moves)
    bool                       swapped = false;   // its parts lie in the memory of the whole tensors of its group (parts::halves)
};

using tensor_list = std::vector<std::pair<ggml_tensor *, const llama_kv_cache *>>;

// the weights, or a memory's tensors, with their parts on every card
struct parts {
    std::vector<placed>                  t;
    std::vector<ggml_context_ptr>        ctx;    // per card
    std::vector<ggml_backend_buffer_ptr> buf;    // per card: the parts that lie in no whole tensor's memory
    std::vector<halves_group>            halves; // the tensors whose parts lie in each other's memory (llama-halves-fork.h), by their places in t
    std::vector<ggml_context_ptr>        spare_ctx;
    std::vector<ggml_backend_buffer_ptr> spare_buf;
    std::vector<ggml_tensor *>           spare;  // per card: where the parts of the first group cut by columns lie
};

struct state {
    llama_meta_device_get_split_state_userdata ud = {};
    size_t                               n = 0;          // cards
    std::vector<ggml_backend_t>          cards;          // the context's own backend of each card
    ggml_backend_t                       host = nullptr; // and the CPU's
    ggml_backend_buffer_ptr              land;           // pinned host memory between two places
    parts                                w, kv;
    std::map<const ggml_tensor *, const placed *> of;    // a tensor a graph reads: its placement
    std::map<const ggml_cgraph *, ggml_msplit *>  run;   // a graph: its cut over the cards
    std::set<const ggml_cgraph *>                 cut;   // the graphs whose cut is in force
    llm_graph_result_ptr    res[2];                      // the graphs of the mode that is not in force
    llm_graph_result *      active = nullptr;
    bool on      = false;                   // the calls run on the parts
    bool off     = false;                   // tried once and refused
    bool kv_off  = false;                   // refused for this KV: a memory made again is asked again
    bool kv_made = false;                   // the KV has its parts
    struct kept { int o; std::array<int64_t, 3> shape; llm_graph_result_ptr res; };
    std::list<kept> others;                 // the cut graphs of other pass shapes, the last used first
    std::array<int64_t, 3> shape[2] = {};   // of the current graphs
    int     n_cut = 0;                      // cuts since the last change of place, and their time
    int64_t cut_us = 0;
    std::set<int> whole;                    // the layers whose KV a draft reads in place: their attention is not cut
    std::set<int> alone;                    // and those without a twin on every other card, where the parts lie in the memory of the whole matrices (swap)
    bool swap = false;                      // the weights' parts lie there, else beside the whole matrices
    bool w_on = false;                      // the weights lie in parts now (the KV may be whole: read outside a graph between two calls of an answer)
};
std::map<const void *, state> g_state;      // a context's calls come from one thread
std::map<const void *, std::set<int>> g_draft_reads;   // a target's context: the layers its draft reads

// the layer whose KV a tensor of the attention works on ("blk.58.attn_q.weight", "cache_k_l58"), -1: none
int attn_layer(const ggml_tensor * t, const llama_model & model) {
    const std::string name = t->name;
    if (name.compare(0, 4, "blk.") == 0 && name.find(".attn_") != std::string::npos) { return (int) model.hparams.kv_source((uint32_t) std::stoul(name.substr(4))); }
    const size_t l = name.compare(0, 6, "cache_") == 0 ? name.find("_l", 6) : std::string::npos;
    return l == std::string::npos || l + 2 >= name.size() || !isdigit((unsigned char) name[l + 2]) ? -1 : std::stoi(name.substr(l + 2));
}

// all of a cut tensor lies on its home card h, and its part there is the tensor itself: nothing to move
bool stays(const placed & p, size_t h) {
    return p.st.axis >= 0 && p.st.axis < GGML_MAX_DIMS && p.st.ne[h] == p.t->ne[p.st.axis] && p.part[h]->buffer == p.t->buffer;
}

constexpr size_t LAND = (size_t) 32 << 20;  // the landing memory in all (user 2026-12-08: 32 MB at most)

struct chunk { const placed * p; int64_t r0, r1; };   // the rows (nb[1] bytes each) that go in one step

// card j's bytes of a tensor cut along one axis: fn(offset in the whole tensor, bytes), in the order they lie in the part
template <typename F> void part_ranges(const ggml_tensor * t, const ggml_msplit_state & st, size_t n, size_t j, F fn) {
    const int    d     = st.axis;
    const size_t total = ggml_nbytes(t);
    const size_t run   = d + 1 < GGML_MAX_DIMS ? t->nb[d + 1] : total;   // one pass along the axis
    const auto   at    = [&](int64_t x) { return d == 0 ? ggml_row_size(t->type, x) : (size_t) x * t->nb[d]; };
    for (size_t o = 0; run > 0 && o < total; o += run) {
        int64_t x = 0;
        for (uint32_t g = 0; g < st.n_segments; ++g) {   // a fused matrix (Q, K and V in one) is cut inside each of its blocks
            for (uint32_t i = 0; i < st.nr[g]; ++i) {
                for (size_t k = 0; k < n; ++k) {
                    const int64_t ne = st.ne[g * n + k];
                    if (k == j && ne > 0) { fn(o + at(x), at(x + ne) - at(x)); }
                    x += ne;
                }
            }
        }
    }
}

// a whole tensor's bytes to its parts (set) or back, through ordinary RAM
void through_ram(const state & s, const placed & p, std::vector<uint8_t> & all, bool set) {
    std::vector<uint8_t> one;
    const bool cut = p.st.axis >= 0 && p.st.axis < GGML_MAX_DIMS;
    for (size_t j = 0; j < s.n; ++j) {
        ggml_tensor * q = p.part[j];
        const size_t nb = ggml_nbytes(q);
        if (nb == 0 || (set && q->buffer == p.t->buffer)) { continue; }   // nothing of it on this card, or the part is the whole tensor's own memory
        one.resize(nb);
        if (!set) { ggml_backend_tensor_get(q, one.data(), 0, nb); }
        const size_t w = ggml_row_size(q->type, q->ne[0]);   // a row of the part: the next one starts nb[1] behind it (gaps: llama-halves-fork.h)
        size_t at = 0;
        const auto in = [&] { return one.data() + at / w * q->nb[1] + at % w; };
        if (cut) { part_ranges(p.t, p.st, s.n, j, [&](size_t o, size_t b) { if (set) { memcpy(in(), all.data() + o, b); } else { memcpy(all.data() + o, in(), b); } at += b; }); }
        else if (set) { memcpy(one.data(), all.data(), nb); }
        else          { memcpy(all.data(), one.data(), nb); }
        if (set) { ggml_backend_tensor_set(q, one.data(), 0, nb); }
        else if (!cut) { return; }   // a copy on every card, or all of it on one: read once
    }
}

// rows of a tensor between its whole place and its parts, a step on every home card at a time; while the second half of a step runs, the first half of the next one does
void copy_rows(state & s, const std::vector<std::vector<chunk>> & jobs, bool to_parts) {
    const size_t H = jobs.size(), slice = LAND / (2 * H);
    char * land = (char *) ggml_backend_buffer_get_base(s.land.get());
    size_t steps = 0;
    for (const auto & j : jobs) { steps = std::max(steps, j.size()); }
    const auto parts_do = [&](const chunk & c, char * at, bool set) {
        const placed & p = *c.p;
        const size_t row = p.t->nb[1];
        size_t  off = 0;   // of card j's columns in a row (cut by columns)
        int64_t a   = 0;   // card j's first row (cut by rows)
        for (size_t j = 0; j < s.n; ++j) {
            ggml_backend_t be = s.cards[j];
            ggml_tensor * q = p.part[j];
            const bool in_place = q->buffer == p.t->buffer;   // the part is the whole matrix's own rows
            if (p.st.axis == GGML_BACKEND_SPLIT_AXIS_0) {
                if (q->ne[0] > 0) {
                    const size_t w = q->nb[1];
                    if (set) { ggml_backend_tensor_set_2d_async(be, q, at + off, (size_t) c.r0 * w, w, (size_t) (c.r1 - c.r0), w, row); }
                    else     { ggml_backend_tensor_get_2d_async(be, q, at + off, (size_t) c.r0 * w, w, (size_t) (c.r1 - c.r0), w, row); }
                    off += w;
                }
            } else if (p.st.axis == GGML_BACKEND_SPLIT_AXIS_1) {
                const msplit_rows r = msplit_rows_in(c.r0, c.r1, a, a + q->ne[1]);
                if (r.n > 0 && !in_place) {
                    char * d = at + (size_t) (r.first - c.r0) * row;
                    if (set) { ggml_backend_tensor_set_async(be, q, d, (size_t) (r.first - a) * row, (size_t) r.n * row); }
                    else     { ggml_backend_tensor_get_async(be, q, d, (size_t) (r.first - a) * row, (size_t) r.n * row); }
                }
                a += q->ne[1];
            } else if (!in_place && (p.st.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || p.st.ne[j] != 0)) {   // a copy on every card, or all of it on one
                if (set) { ggml_backend_tensor_set_async(be, q, at, (size_t) c.r0 * row, (size_t) (c.r1 - c.r0) * row); }
                else     { ggml_backend_tensor_get_async(be, q, at, (size_t) c.r0 * row, (size_t) (c.r1 - c.r0) * row); return; }
            }
        }
    };
    const auto whole_do = [&](size_t h, const chunk & c, char * at, bool set) {
        const size_t row = c.p->t->nb[1];
        if (set) { ggml_backend_tensor_set_async(s.cards[h], c.p->t, at, (size_t) c.r0 * row, (size_t) (c.r1 - c.r0) * row); }
        else     { ggml_backend_tensor_get_async(s.cards[h], c.p->t, at, (size_t) c.r0 * row, (size_t) (c.r1 - c.r0) * row); }
    };
    const auto wait = [&] { for (ggml_backend_t b : s.cards) { ggml_backend_synchronize(b); } };
    for (size_t i = 0; i < steps; ++i) {
        char * at = land + (i % 2) * H * slice;
        for (size_t h = 0; h < H; ++h) { if (i < jobs[h].size()) { if (to_parts) { whole_do(h, jobs[h][i], at + h * slice, false); } else { parts_do(jobs[h][i], at + h * slice, false); } } }
        wait();   // this step has landed, the one before has left: its half is free for the next
        for (size_t h = 0; h < H; ++h) { if (i < jobs[h].size()) { if (to_parts) { parts_do(jobs[h][i], at + h * slice, true); } else { whole_do(h, jobs[h][i], at + h * slice, true); } } }
    }
    wait();
}

// cut inside each of several blocks (the fused matrices and the states of recurrent layers)
bool in_blocks(const ggml_msplit_state & st) { return st.n_segments != 1 || st.nr[0] != 1; }

// a tensor whose rows do not go in steps: cut inside blocks, along a later axis, or by rows with more than two dimensions
bool no_steps(const placed & p) {
    return in_blocks(p.st) || p.st.axis == GGML_BACKEND_SPLIT_AXIS_2 || p.st.axis == GGML_BACKEND_SPLIT_AXIS_3 || (p.st.axis == GGML_BACKEND_SPLIT_AXIS_1 && p.t->ne[2] * p.t->ne[3] != 1);
}

// the rows of a tensor that hold something: of a KV the cells up to the last one in use, of anything else all
int64_t rows_in_use(const placed & p) {
    if (!p.kv) { return ggml_nrows(p.t); }
    int64_t u = 0;
    for (const auto & cells : p.kv->cells_get_fork()) { u = std::max<int64_t>(u, cells.used_max_p1()); }
    return std::min(p.t->ne[1], u);
}

// the bytes a tensor holds, read from its whole place or from its parts
void gather(const state & s, const placed & p, bool in_parts, std::vector<uint8_t> & all) {
    all.assign(ggml_nbytes(p.t), 0);
    if (in_parts) { through_ram(s, p, all, false); } else { ggml_backend_tensor_get(p.t, all.data(), 0, all.size()); }
}

enum { BESIDE = 1, SWAPPED = 2 };   // the tensors whose parts lie beside them, and those whose parts lie in each other's memory

// --moe split-by-pass=2: what the tensors held before a change of place is what they hold after it, byte for byte
struct move_check {
    const state & s; const parts & ps; const bool to_parts; const int which; const bool on;
    std::vector<size_t> before;
    move_check(const state & s, const parts & ps, bool to_parts, int which) : s(s), ps(ps), to_parts(to_parts), which(which),
        on([] { const char * o = llama_moe_get_opt("split-by-pass"); return o && atoi(o) == 2; }()) { if (on) { before = sums(!to_parts); } }
    std::vector<size_t> sums(bool in_parts) const {
        std::vector<size_t> r;
        std::vector<uint8_t> all;
        for (const placed & p : ps.t) {
            if (!(which & (p.swapped ? SWAPPED : BESIDE))) { r.push_back(0); continue; }
            gather(s, p, in_parts, all);
            r.push_back(std::hash<std::string_view>()({ (const char *) all.data(), p.kv ? (size_t) rows_in_use(p) * p.t->nb[1] : all.size() }));   // a KV: the first stream's rows in use
        }
        return r;
    }
    void done() const {
        if (!on) { return; }
        const std::vector<size_t> after = sums(to_parts);
        size_t n = 0, wrong = 0;
        for (size_t i = 0; i < after.size(); ++i) {
            n += (which & (ps.t[i].swapped ? SWAPPED : BESIDE)) != 0;
            if (after[i] != before[i] && wrong++ < 4) { LLAMA_LOG_ERROR("matrix split check: %s is not what it was before the change of place\n", ps.t[i].t->name); }
        }
        LLAMA_LOG_WARN("matrix split check: %zu tensors %s, %zu wrong\n", n, to_parts ? "whole -> parts" : "parts -> whole", wrong);
    }
};

// the tensors whose parts lie in each other's memory (parts::halves), from whole to parts or back
size_t swap_halves(state & s, parts & ps, bool to_parts) {
    for (halves_group & g : ps.halves) {   // of a KV the cells in use; with several streams all of it
        g.use = 0;
        for (const int i : g.t) { g.use = std::max(g.use, (size_t) (ps.t[i].t->ne[2] * ps.t[i].t->ne[3] == 1 ? rows_in_use(ps.t[i]) : ggml_nrows(ps.t[i].t))); }
    }
    const auto steps = halves_steps(ps.halves, LAND / 2, to_parts);
    const auto area  = [&](size_t card, int a) { return a == HALVES_SPARE ? ps.spare[card] : ps.t[a].t; };
    const auto wait  = [&] { for (ggml_backend_t b : s.cards) { ggml_backend_synchronize(b); } };
    size_t bytes = 0;
    for (size_t i = 0; i < steps.size(); ++i) {
        char * const land = (char *) ggml_backend_buffer_get_base(s.land.get()) + (i % 2) * (LAND / 2);
        char * at = land;
        for (const halves_copy & k : steps[i]) {
            ggml_backend_tensor_get_2d_async(s.cards[k.from], area(k.from, k.from_area), at, k.from_at, k.width, k.n, k.from_row, k.width);
            at += k.n * k.width;
        }
        wait();   // this step has landed, the one before has left: its half is free for the next
        at = land;
        for (const halves_copy & k : steps[i]) {
            ggml_backend_tensor_set_2d_async(s.cards[k.to], area(k.to, k.to_area), at, k.to_at, k.width, k.n, k.to_row, k.width);
            at += k.n * k.width;
        }
        bytes += at - land;
    }
    wait();
    return bytes;
}

// the tensors of ps from their whole places to their parts or back: of a KV the rows in use
size_t move(state & s, const matrix_split_ctx & c, parts & ps, bool to_parts, int which = BESIDE | SWAPPED) {
    const move_check check(s, ps, to_parts, which);
    std::vector<std::vector<chunk>> jobs(s.n);
    size_t bytes = 0;
    std::vector<uint8_t> all;
    for (const placed & p : ps.t) {
        if (p.swapped || !(which & BESIDE)) { continue; }
        if (no_steps(p)) {
            // shortcut: such a tensor goes whole through ordinary RAM; its own steps once a model of this mode has large ones
            const size_t nb = ggml_nbytes(p.t);
            all.resize(nb);
            if (to_parts) { ggml_backend_tensor_get(p.t, all.data(), 0, nb); }
            through_ram(s, p, all, to_parts);
            if (!to_parts) { ggml_backend_tensor_set(p.t, all.data(), 0, nb); }
            bytes += nb;
            continue;
        }
        const size_t h = std::find(c.bufts.begin(), c.bufts.end(), ggml_backend_buffer_get_type(p.t->buffer)) - c.bufts.begin();
        if (h >= s.n) { GGML_ABORT("matrix split: '%s' lies in a buffer of no card of this context", p.t->name); }
        if (stays(p, h)) { continue; }
        const int64_t rows = ggml_nrows(p.t), step = std::max<int64_t>(1, (int64_t) (LAND / (2 * s.n) / p.t->nb[1])), n = rows_in_use(p), per = p.kv ? p.t->ne[1] : rows;
        for (int64_t st = 0; st < rows && n > 0; st += per) {
            for (int64_t r = 0; r < n; r += step) { jobs[h].push_back({ &p, st + r, st + std::min(n, r + step) }); }
            bytes += (size_t) n * p.t->nb[1];
        }
    }
    copy_rows(s, jobs, to_parts);
    if (which & SWAPPED) { bytes += swap_halves(s, ps, to_parts); }
    check.done();
    return bytes;
}

bool one_axis(const ggml_msplit_state & st) { return st.axis >= 0 && st.axis < GGML_MAX_DIMS; }
void all_on(placed & p, size_t n, size_t h) {
    for (size_t j = 0; j < n; ++j) { p.st.ne[j] = j == h ? p.t->ne[p.st.axis] : 0; }
    p.st.n_segments = 1; p.st.nr[0] = 1;
}
// every card's part is as large as the others', in whole bytes of a row: the tensor can change places with twins (llama-halves-fork.h)
bool even(const state & s, const placed & p) {
    bool r = !no_steps(p) && one_axis(p.st);
    for (size_t j = 0; j < s.n && r; ++j) { r = p.st.ne[j] * (int64_t) s.n == p.t->ne[p.st.axis]; }
    return r && (p.st.axis == GGML_BACKEND_SPLIT_AXIS_1 || p.t->nb[1] % s.n == 0);
}

// The weights that change places. A layer has two units, its attention and the rest, a recurrent layer is one; a unit needs a twin on every other card: the same tensors, cut the same
// way. A unit without twins is not cut: it stays whole on its card and needs nothing beside it (s.alone: then its KV or its states neither)
void pair_weights(state & s, const llama_model & model, parts & ps, const std::vector<size_t> & home) {
    const int n_layer = (int) model.hparams.n_layer();
    for (int il = 0; il < n_layer; ++il) { if ((int) model.hparams.kv_source((uint32_t) il) != il) { return; } }   // shortcut: layers that read another's KV would have to go together with it
    const auto recurrent = [&](int il) { return il < n_layer && model.hparams.is_recr((uint32_t) il); };
    using unit = std::pair<int, bool>;   // (layer, is it the attention)
    std::map<unit, std::map<std::string, size_t>> units;   // the names behind "blk.N" and their places in ps.t
    for (size_t i = 0; i < ps.t.size(); ++i) {
        const std::string name = ps.t[i].t->name;
        const size_t      dot  = name.compare(0, 4, "blk.") == 0 ? name.find('.', 4) : std::string::npos;
        if (dot == std::string::npos || !one_axis(ps.t[i].st)) { continue; }
        const int il = atoi(name.c_str() + 4);
        units[{ il, name.compare(dot, 6, ".attn_") == 0 && !recurrent(il) }][name.substr(dot)] = i;
    }
    std::map<std::string, std::vector<std::vector<unit>>> like;   // the units with the same tensors, by card
    for (const auto & [u, ts] : units) {
        const size_t h = home[ts.begin()->second];
        std::string key = u.second ? "attention" : "rest";
        bool ok = h < s.n && u.first < n_layer;   // a layer behind the last is a draft's, whose context reads it whole
        for (const auto & [name, i] : ts) {
            const placed & p = ps.t[i];
            ok = ok && home[i] == h && (even(s, p) || in_blocks(p.st));
            key += name + format(" %d %lld %lld %d", (int) p.t->type, (long long) p.t->ne[0], (long long) p.t->ne[1], (int) p.st.axis);
        }
        if (ok) { auto & l = like[key]; l.resize(s.n); l[h].push_back(u); }
    }
    std::set<unit> twins;
    for (const auto & [key, l] : like) {
        size_t m = l[0].size();
        for (const auto & one : l) { m = std::min(m, one.size()); }
        for (size_t x = 0; x < m; ++x) {
            for (const auto & one : l) { twins.insert(one[x]); }
            for (const auto & [name, i] : units[l[0][x]]) {
                const placed & p = ps.t[i];
                if (!even(s, p)) { continue; }   // cut inside blocks: its parts lie beside it
                halves_group g;
                for (const auto & one : l) { g.t.push_back((int) units[one[x]].at(name)); }
                g.rows = (size_t) ggml_nrows(p.t); g.row_b = p.t->nb[1]; g.columns = p.st.axis == GGML_BACKEND_SPLIT_AXIS_0;
                ps.halves.push_back(std::move(g));
            }
        }
    }
    for (const auto & [u, ts] : units) {
        if (twins.count(u)) { continue; }
        if (u.second || recurrent(u.first)) { s.alone.insert(u.first); }
        for (const auto & [name, i] : ts) { if (home[i] < s.n) { all_on(ps.t[i], s.n, home[i]); } }
    }
}

// The KV tensors that change places: any of the same shape are twins. Its cells keep their rows, the attention reads them with the gaps
void pair_kv(const state & s, parts & ps, const std::vector<size_t> & home) {
    std::map<std::string, std::vector<std::vector<int>>> like;
    for (size_t i = 0; i < ps.t.size(); ++i) {
        const placed & p = ps.t[i];
        if (!p.kv || home[i] >= s.n || p.st.axis != GGML_BACKEND_SPLIT_AXIS_0 || !even(s, p)) { continue; }
        auto & l = like[format("%d %lld %lld %lld", (int) p.t->type, (long long) p.t->ne[0], (long long) p.t->ne[1], (long long) p.t->ne[2])];
        l.resize(s.n); l[home[i]].push_back((int) i);
    }
    for (const auto & [key, l] : like) {
        size_t m = l[0].size();
        for (const auto & one : l) { m = std::min(m, one.size()); }
        for (size_t x = 0; x < m; ++x) {
            halves_group g;
            for (const auto & one : l) { g.t.push_back(one[x]); }
            g.rows = (size_t) ggml_nrows(ps.t[g.t[0]].t); g.row_b = ps.t[g.t[0]].t->nb[1]; g.columns = g.gaps = true;
            ps.halves.push_back(std::move(g));
        }
    }
}

bool swap_allowed() { const char * o = llama_moe_get_opt("halves-swap"); return !o || atoi(o) != 0; }

// The parts of the tensors ts on every card: the weights' (kind 2) or a memory's (kind 1). false: a card does not hold them, or a tensor is cut in a way this mode does not move.
// need: nothing is taken, only what each card would have to give is added to it
bool make_parts(state & s, const matrix_split_ctx & c, const tensor_list & ts, parts & ps, int kind, std::vector<size_t> * need = nullptr) {
    ps = parts();
    if (kind == 2) { s.alone.clear(); }
    ps.t.reserve(ts.size());
    std::vector<size_t> home;   // the card a tensor lies whole on
    for (const auto & [t, kv] : ts) {   // how each is cut
        placed p = { t, llama_meta_device_get_split_state(t, &s.ud), std::vector<ggml_tensor *>(s.n, nullptr), kv };
        if (p.st.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) { p.st.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED; }   // no rule: a copy on every card
        if (t->view_src || p.st.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            LLAMA_LOG_WARN("matrix split: %s is %s: this mode has no parts for it\n", t->name, t->view_src ? "a view of another tensor" : "a sum in parts");
            ps = parts();
            return false;
        }
        if (t == c.model.output && t != c.model.tok_embd && p.st.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && t->ne[2] * t->ne[3] == 1) {
            // the embeddings used as the output matrix (Gemma): the rule goes by the name and copies them; as an output each card computes its share of the vocabulary
            p.st.axis = GGML_BACKEND_SPLIT_AXIS_1;
            for (size_t j = 0; j < s.n; ++j) { p.st.ne[j] = t->ne[1] * (int64_t) (j + 1) / (int64_t) s.n - t->ne[1] * (int64_t) j / (int64_t) s.n; }
        }
        home.push_back(std::find(c.bufts.begin(), c.bufts.end(), ggml_backend_buffer_get_type(t->buffer)) - c.bufts.begin());
        // a draft reads this layer's KV in place, or its attention has no twin: all of its heads on the card it lies on
        const int il = attn_layer(t, c.model);
        if (one_axis(p.st) && home.back() < s.n && (s.whole.count(il) || s.alone.count(il))) { all_on(p, s.n, home.back()); }
        ps.t.push_back(std::move(p));
    }
    bool ok = true;
    if (kind == 2 && s.swap) { pair_weights(s, c.model, ps, home); ok = !ps.halves.empty(); }   // no twins: nothing would be cut
    if (kind == 1 && swap_allowed()) { pair_kv(s, ps, home); }
    halves_sort(ps.halves);
    std::vector<int> group(ps.t.size(), -1);
    for (size_t g = 0; g < ps.halves.size(); ++g) { for (const int i : ps.halves[g].t) { group[i] = (int) g; ps.t[i].swapped = true; } }
    const auto card_ctx = [](size_t n) { ggml_init_params ip = { n * ggml_tensor_overhead(), nullptr, true }; return ggml_context_ptr(ggml_init(ip)); };
    llama_pool_who_fork(kind, kind == 2 ? "the parts of the weights" : "the parts of the KV");
    for (size_t j = 0; j < s.n && ok && halves_spare(ps.halves) > 0; ++j) {
        size_t behind = 0;   // what a card reads behind a matrix whose rows are no whole number of its kernels' steps
        for (const halves_group & g : ps.halves) {
            if (!halves_chained(g)) { continue; }
            const ggml_context_ptr one = card_ctx(1);
            const ggml_tensor * q = ggml_msplit_part_shape(one.get(), ps.t[g.t[0]].t, &ps.t[g.t[0]].st, s.n, j);
            behind = std::max(behind, ggml_backend_buft_get_alloc_size(c.bufts[j], q) - ggml_nbytes(q));
        }
        ps.spare_ctx.push_back(card_ctx(1));
        ps.spare.push_back(ggml_new_tensor_1d(ps.spare_ctx.back().get(), GGML_TYPE_I8, (int64_t) (halves_spare(ps.halves) + behind)));
        if (need) { (*need)[j] += ggml_backend_alloc_ctx_tensors_from_buft_size(ps.spare_ctx.back().get(), c.bufts[j]); continue; }
        ps.spare_buf.emplace_back(ggml_backend_alloc_ctx_tensors_from_buft(ps.spare_ctx.back().get(), c.bufts[j]));
        ok = ps.spare_buf.back() != nullptr;
    }
    for (size_t j = 0; j < s.n; ++j) { ps.ctx.push_back(card_ctx(ts.size() + 1)); }
    ps.buf.resize(s.n);
    for (size_t i = 0; i < ps.t.size() && ok; ++i) {
        placed & p = ps.t[i];
        ggml_tensor * t = p.t;
        const size_t h    = home[i];
        const bool   cut  = one_axis(p.st);
        const bool   all  = cut && !in_blocks(p.st) && h < s.n && p.st.ne[h] == t->ne[p.st.axis];
        const bool   rows = p.st.axis == GGML_BACKEND_SPLIT_AXIS_1 && !in_blocks(p.st) && t->ne[2] * t->ne[3] == 1;
        const bool   same = p.st.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || p.st.axis == GGML_BACKEND_SPLIT_AXIS_NONE;
        int64_t first = 0;
        for (size_t j = 0; j < s.n; ++j) {
            ggml_tensor * q = ggml_msplit_part_shape(ps.ctx[j].get(), t, &p.st, s.n, j);
            if (group[i] >= 0 && need) {
                q->data = t->data;   // it takes nothing
            } else if (group[i] >= 0) {
                const halves_group & g  = ps.halves[group[i]];
                const halves_place   at = halves_part(ps.halves, (size_t) group[i], j, h);
                const ggml_tensor *  area = at.area == HALVES_SPARE ? ps.spare[j] : ps.t[at.area].t;
                if (g.columns && g.gaps) { std::copy(t->nb, t->nb + GGML_MAX_DIMS, q->nb); }
                q->buffer = area->buffer;
                q->data   = (char *) area->data + at.at;
                ok = ok && (char *) q->data + (g.gaps ? ggml_nbytes(q) : ggml_backend_buft_get_alloc_size(c.bufts[j], q)) <= (char *) ggml_backend_buffer_get_base(q->buffer) + ggml_backend_buffer_get_size(q->buffer);
            } else if (j == h && ggml_nbytes(q) > 0 && (all || (kind == 2 && (rows || same)))) {
                // a weight's rows lie in the whole matrix already: on the card of its layer the part is that memory, as is all of a tensor that is not cut there.
                // Else a KV's part is cut by columns: a copy of its own
                q->buffer = t->buffer;
                q->data   = (char *) t->data + (rows ? (size_t) first * t->nb[1] : 0);
            }
            first += q->ne[1];
            p.part[j] = q;
        }
    }
    for (size_t j = 0; j < s.n && ok; ++j) {
        bool any = false;   // a card whose parts are all rows of whole matrices, or empty, needs no memory
        for (ggml_tensor * q = ggml_get_first_tensor(ps.ctx[j].get()); q; q = ggml_get_next_tensor(ps.ctx[j].get(), q)) { any = any || (q->data == nullptr && ggml_nbytes(q) > 0); }
        if (!any) { continue; }
        if (need) { (*need)[j] += ggml_backend_alloc_ctx_tensors_from_buft_size(ps.ctx[j].get(), c.bufts[j]); continue; }
        ps.buf[j].reset(ggml_backend_alloc_ctx_tensors_from_buft(ps.ctx[j].get(), c.bufts[j]));
        ok = ps.buf[j] != nullptr;
        if (ok && kind == 2) { ggml_backend_buffer_set_usage(ps.buf[j].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS); }
        else if (ok)         { ggml_backend_buffer_clear(ps.buf[j].get(), 0); }   // a cell no text has used is masked, not skipped: what it holds must be a number
    }
    llama_pool_who_fork(0, "a graph");
    if (!ok || need) { ps = parts(); }
    return ok;
}

// Do the cards hold the parts of the weights and of the KV and the graph of a full pass in what they have free now. swap: the weights' parts in the memory of the whole matrices
bool room_for_parts(state & s, const matrix_split_ctx & c, const tensor_list & w, const tensor_list & kv, bool swap, std::string & said) {
    std::vector<size_t> need(s.n, 0);
    s.swap = swap;
    bool ok = make_parts(s, c, w, s.w, 2, &need) && make_parts(s, c, kv, s.kv, 1, &need);   // in this order: a KV follows its layer's attention
    said += swap ? "in their memory" : "beside the whole layers";
    if (!ok) { said += " no parts can be made"; return false; }
    for (size_t j = 0; j < s.n; ++j) {
        size_t f = 0, t = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(c.backends[j]), &f, &t);
        const size_t graph = ggml_backend_sched_get_buffer_size(c.sched.get(), c.backends[j]);
        ok = ok && need[j] + graph <= f;
        said += format("%s %.0f + %.0f of %.0f MiB", j ? "," : "", need[j] / 1048576.0, graph / 1048576.0, f / 1048576.0);
    }
    return ok;
}

// the planner's order for a tensor a graph reads, and card j's part of it: what the cut asks (ggml-matrix-split-fork.h)
ggml_msplit_state leaf_of(const ggml_tensor * t, void * ud) {
    const state & s = *(const state *) ud;
    const auto it = s.of.find(t);
    if (it != s.of.end()) { return it->second->st; }
    ggml_msplit_state st = { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };   // a tensor in RAM: the same for every card
    return st;
}
ggml_tensor * part_of(const ggml_tensor * t, size_t j, void * ud) {
    const state & s = *(const state *) ud;
    const auto it = s.of.find(t);
    return it == s.of.end() ? nullptr : it->second->part[j];
}

// the parts changed: every graph is cut again, on the parts as they are now
void parts_changed(state & s) {
    for (auto & kv : s.run) { ggml_msplit_free(kv.second); }
    s.run.clear();
    s.cut.clear();
    s.of.clear();
    for (const placed & p : s.w.t)  { s.of[p.t] = &p; }
    for (const placed & p : s.kv.t) { s.of[p.t] = &p; }
}

// the caches of a memory this mode knows; none: it stays on whole layers
std::vector<const llama_kv_cache *> caches_of(const llama_memory_i * m) {
    if (const auto * k = dynamic_cast<const llama_kv_cache *>(m))      { return { k }; }
    if (const auto * w = dynamic_cast<const llama_kv_cache_iswa *>(m)) { return { w->get_base(), w->get_swa() }; }
    if (const auto * h = dynamic_cast<const llama_memory_hybrid *>(m))      { return caches_of(h->get_mem_attn()); }
    if (const auto * h = dynamic_cast<const llama_memory_hybrid_iswa *>(m)) { return caches_of(h->get_mem_attn()); }
    return {};
}

// the states of a memory's recurrent layers, null: it has none
const llama_memory_recurrent * recurrent_of(const llama_memory_i * m) {
    if (const auto * h = dynamic_cast<const llama_memory_hybrid *>(m))      { return h->get_mem_recr(); }
    if (const auto * h = dynamic_cast<const llama_memory_hybrid_iswa *>(m)) { return h->get_mem_recr(); }
    return nullptr;
}

bool refuse(state & s, const char * why) {
    s.off = true;
    s.w = parts();
    LLAMA_LOG_WARN("matrix split: %s: every call stays on whole layers per card\n", why);
    return false;
}

// the tensors a memory keeps on the cards; in_ram: some of them lie in host memory
tensor_list memory_tensors(const llama_memory_i * m, bool & in_ram) {
    tensor_list ts;
    const llama_kv_cache * k = nullptr;
    const auto take = [&](ggml_tensor * t) {
        if (t->view_src) { return; }   // the cache's view of one stream: no memory of its own
        ts.push_back({ t, k });
        in_ram = in_ram || !t->buffer || ggml_backend_buffer_is_host(t->buffer);
    };
    for (const llama_kv_cache * one : caches_of(m)) { k = one; one->visit_tensors_fork(take); }
    k = nullptr;
    if (const llama_memory_recurrent * r = recurrent_of(m)) { r->visit_tensors_fork(take); }
    return ts;
}

// the weights' parts go: the next change to the parts makes them again
void drop_weights(matrix_split_ctx & c, state & s) {
    matrix_merge_fork(c, true);
    s.w = parts();
    s.cards.clear();
    parts_changed(s);
}

state * on_parts(const void * key) { const auto it = g_state.find(key); return it != g_state.end() && it->second.on ? &it->second : nullptr; }

}   // namespace

bool matrix_split_on_fork(const void * key) { return on_parts(key) != nullptr; }

void matrix_split_draft_reads_fork(const void * key, int il) {
    if (il < 0) { g_draft_reads.erase(key); } else { g_draft_reads[key].insert(il); }
}

bool matrix_split_fork(matrix_split_ctx & c, bool & fresh) {
    state & s = g_state[c.key];
    fresh = false;
    if (const std::set<int> & whole = g_draft_reads[c.key]; s.whole != whole) {   // a draft came or went: the parts are made again
        drop_weights(c, s);
        matrix_split_drop_kv_fork(c);
        s.whole = whole;
    }
    if (s.on) { return true; }
    if (s.off || s.kv_off || !c.memory) { return false; }
    const int64_t t0 = ggml_time_us();
    bool in_ram = false;
    tensor_list kv;
    if (!s.kv_made) { kv = memory_tensors(c.memory, in_ram); }
    if (in_ram) {
        s.kv_off = true;
        LLAMA_LOG_WARN("matrix split: the KV lies in RAM: whole layers per card with this context\n");
        return false;
    }
    if (s.cards.empty()) {   // once a context, and again behind a growth of its KV: the parts of the weights
        s.n = c.model.devices.size();
        if (s.n < 2 || c.backends.size() < s.n + 1) { return refuse(s, "one card"); }
        for (size_t j = 0; j < s.n; ++j) { if (ggml_backend_get_device(c.backends[j]) != c.model.devices[j].dev) { return refuse(s, "the context's cards are not the model's"); } }
        if (caches_of(c.memory).empty()) { return refuse(s, "a memory without a KV cache"); }
        s.ud.n_devices = s.n; s.ud.model = &c.model;
        if (!s.land) {
            ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(c.model.devices[0].dev);
            s.land.reset(ggml_backend_buft_alloc_buffer(host ? host : ggml_backend_cpu_buffer_type(), LAND));
        }
        tensor_list ts;
        for (const auto & one : c.model.tensors_by_name) {
            ggml_tensor * t = one.second;
            if (t && t->buffer && !ggml_backend_buffer_is_host(t->buffer)) { ts.push_back({ t, nullptr }); }
        }
        // Beside the whole matrices while the cards have the room for both: a change of mode then moves only the KV. Else in their memory: twin layers change places.
        // --moe halves-swap=0: beside them or not at all, the KV's too; 1: always in their memory
        const char * o = llama_moe_get_opt("halves-swap");
        std::string said;
        if (!s.land || !((!(o && atoi(o) != 0) && room_for_parts(s, c, ts, kv, false, said)) || (swap_allowed() && room_for_parts(s, c, ts, kv, true, said)))) {
            return refuse(s, ("the cards do not hold the parts of the weights and of the KV: " + said).c_str());
        }
        if (!make_parts(s, c, ts, s.w, 2)) { return refuse(s, "a card did not give the memory for the parts of the weights"); }
        s.cards.assign(c.backends.begin(), c.backends.begin() + s.n);
        s.host = c.backends.back();
        parts_changed(s);
        const size_t b = move(s, c, s.w, true, BESIDE);   // once, now; the others change places with every change of mode
        size_t own = 0, paired = 0;
        for (const auto & bf : s.w.buf)       { own += bf ? ggml_backend_buffer_get_size(bf.get()) : 0; }
        for (const auto & bf : s.w.spare_buf) { own += ggml_backend_buffer_get_size(bf.get()); }
        for (const halves_group & g : s.w.halves) { paired += g.t.size() * g.rows * g.row_b; }
        std::string kept;
        for (const int il : s.whole) { kept += (kept.empty() ? "; a draft reads the KV of layers " : ", ") + std::to_string(il); }
        if (!s.alone.empty()) { kept += format("%s%zu layers have no twin on the other cards", kept.empty() ? "; " : " and ", s.alone.size()); }
        LLAMA_LOG_WARN("matrix split: %zu weight tensors lie in parts on %zu cards, %s: %.0f MiB beside the whole layers (%.0f MiB filled), %.0f MiB change place for an answer, %.2f s%s%s\n",
                       s.w.t.size(), s.n, said.c_str(), own / 1048576.0, b / 1048576.0, paired / 1048576.0, (ggml_time_us() - t0) / 1e6, kept.c_str(),
                       kept.empty() ? "" : ": their attention stays whole on their card");
    }
    if (!s.kv_made) {
        if (!make_parts(s, c, kv, s.kv, 1)) {
            s.kv_off = true;
            LLAMA_LOG_WARN("matrix split: the cards do not hold the KV's parts: whole layers per card with this context\n");
            return false;
        }
        s.kv_made = true;
        parts_changed(s);
        fresh = true;
    }
    ggml_backend_sched_synchronize(c.sched.get());
    const int64_t t1 = ggml_time_us();
    const size_t moved = move(s, c, s.kv, true);
    const int64_t t2 = ggml_time_us();
    const size_t swapped = s.w_on ? 0 : move(s, c, s.w, true, SWAPPED);
    const int64_t t3 = ggml_time_us();
    s.w_on = true;
    if (!s.res[0]) { for (int o = 0; o < 2; ++o) { s.res[o] = std::make_unique<llm_graph_result>(c.res[o]->get_max_nodes()); } }
    for (int o = 0; o < 2; ++o) { std::swap(c.res[o], s.res[o]); }
    std::swap(c.active, s.active);
    if (fresh) { c.active = nullptr; }
    s.on = true;
    if (moved + swapped > 0) {
        LLAMA_LOG_WARN("matrix split: the answer runs on every card's parts: %.0f MiB of KV in %.1f ms, %.0f MiB of weights in %.1f ms\n", moved / 1048576.0, (t2 - t1) / 1e3, swapped / 1048576.0,
                       (t3 - t2) / 1e3);
    }
    return true;
}

void matrix_merge_fork(matrix_split_ctx & c, bool weights) {
    const auto it = g_state.find(c.key);
    if (it == g_state.end()) { return; }
    state & s = it->second;
    weights = weights && s.w_on;
    if (!s.on && !weights) { return; }
    ggml_backend_sched_synchronize(c.sched.get());
    const int64_t t0 = ggml_time_us();
    size_t moved = 0;
    if (s.on) {
        moved = move(s, c, s.kv, false);
        for (int o = 0; o < 2; ++o) { std::swap(c.res[o], s.res[o]); }
        std::swap(c.active, s.active);
        c.active = nullptr;   // the scheduler was reset for the parts' graphs: the whole layers' graph is placed again
        s.on = false;
    }
    const size_t swapped = weights ? move(s, c, s.w, false, SWAPPED) : 0;
    if (weights) { s.w_on = false; }
    if (moved + swapped > 0) {
        LLAMA_LOG_WARN("matrix split: whole layers per card again: %.0f MiB of KV and %.0f MiB of weights in %.1f ms; %d graphs cut for the answer, %.0f ms\n", moved / 1048576.0, swapped / 1048576.0,
                       (ggml_time_us() - t0) / 1e3, s.n_cut, s.cut_us / 1e3);
    }
    s.n_cut = 0; s.cut_us = 0;
}

void matrix_split_drop_kv_fork(matrix_split_ctx & c) {
    const auto it = g_state.find(c.key);
    if (it == g_state.end()) { return; }
    matrix_merge_fork(c, false);
    state & s = it->second;
    if (!s.swap && !s.cards.empty()) { drop_weights(c, s); }   // the KV made again may be longer and need their room: the next answer looks at what is left
    s.active  = nullptr;
    s.kv_off  = false;
    s.kv_made = false;
    s.kv      = parts();
    parts_changed(s);   // the graphs' cuts point at the KV's parts
}

void matrix_split_free_fork(matrix_split_ctx & c) {
    matrix_merge_fork(c, true);
    matrix_split_drop_kv_fork(c);
    g_state.erase(c.key);
    g_draft_reads.erase(c.key);
}

void matrix_split_pick_fork(const void * key, int o, const std::array<int64_t, 3> & shape, llm_graph_result_ptr & cur, llm_graph_result *& active) {
    state * sp = on_parts(key);
    if (!sp) { return; }
    state & s = *sp;
    if (!active) { s.cut.clear(); }   // what stopped the current graph from running again (a KV that moved, another sampler) holds for the others too
    if (s.shape[o] != shape) {
        const auto it = std::find_if(s.others.begin(), s.others.end(), [&](const state::kept & k) { return k.o == o && k.shape == shape; });
        llm_graph_result_ptr next = it != s.others.end() ? std::move(it->res) : std::make_unique<llm_graph_result>(cur->get_max_nodes());
        if (it != s.others.end()) { s.others.erase(it); }
        s.others.push_front({ o, s.shape[o], std::move(cur) });
        cur = std::move(next);
        s.shape[o] = shape;
        // shortcut: 8 shapes, more than the lengths a draft's round takes; from the draft's own limit once a longer one is worth it
        if (s.others.size() > 8) {
            const auto old = s.run.find(s.others.back().res->get_gf());
            if (old != s.run.end()) { s.cut.erase(old->first); ggml_msplit_free(old->second); s.run.erase(old); }
            s.others.pop_back();
        }
    }
    active = s.cut.count(cur->get_gf()) ? cur.get() : nullptr;
}

bool matrix_split_cut_fork(const void * key, ggml_cgraph * gf) {
    state * sp = on_parts(key);
    if (!sp) { return false; }
    state & s = *sp;
    ggml_msplit *& m = s.run[gf];
    if (!m) { m = ggml_msplit_new(s.cards.data(), s.n, s.host, leaf_of, part_of, &s); }
    s.cut.erase(gf);
    const int64_t t0 = ggml_time_us();
    if (!ggml_msplit_cut(m, gf)) { return false; }
    s.cut.insert(gf);
    s.n_cut++; s.cut_us += ggml_time_us() - t0;
    static int said = 0;
    if (said++ < 4) {
        LLAMA_LOG_WARN("matrix split: a graph of %d nodes cut over %zu cards in %.1f ms: %d pieces a card, %d sums\n", ggml_graph_n_nodes(gf), s.n, (ggml_time_us() - t0) / 1e3,
                       ggml_msplit_n_pieces(m), ggml_msplit_n_sums(m));
    }
    return true;
}

bool matrix_split_cut_has_fork(const void * key, const ggml_cgraph * gf) {
    const auto it = g_state.find(key);
    return it != g_state.end() && it->second.cut.count(gf) != 0;
}

void matrix_split_cut_drop_fork(const void * key, const ggml_cgraph * gf) {
    const auto it = g_state.find(key);
    if (it != g_state.end()) { it->second.cut.erase(gf); }
}

ggml_status matrix_split_run_fork(const void * key, const ggml_cgraph * gf) {
    state * sp = on_parts(key);
    const auto it = sp ? sp->run.find(gf) : std::map<const ggml_cgraph *, ggml_msplit *>::iterator();
    if (!sp || it == sp->run.end() || !sp->cut.count(gf)) {
        LLAMA_LOG_ERROR("matrix split: a graph that was not cut over the cards was sent to them\n");
        return GGML_STATUS_FAILED;
    }
    return ggml_msplit_run(it->second);
}
