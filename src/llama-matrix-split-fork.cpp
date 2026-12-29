// fork: matrix split by pass, see llama-matrix-split-fork.h
#include "llama-matrix-split-fork.h"

#include "llama-fork.h"
#include "llama-halves-fork.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-idx-iswa.h"
#include "llama-kv-cache-kpool.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include "ggml-backend-fork.h"
#include "../ggml/src/ggml-bell-fork.h"           // GGML_BELL_WIDE_TOK, the longest round of a draft
#include "../ggml/src/ggml-matrix-split-fork.h"   // a graph cut over the cards, its run and its sums: functions, no device

#include <algorithm>
#include <array>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <string_view>

LLAMA_API void llama_pool_who_fork(int kind, const char * who);   // llama-moecache-fork.cpp: what the next allocation is for (1 a KV, 2 weights, 0 a graph)
void * llama_moe_cache_tgt_state_new_fork();              // llama-moecache-fork.cpp: the expert cache's state of one graph (its bells' host chains) while another one's is in force
void   llama_moe_cache_tgt_state_swap_fork(void * st);
void   llama_moe_cache_tgt_state_free_fork(void * st);

extern thread_local bool g_meta_equal_parts_fork;   // src/llama-model.cpp, no header edit

namespace {

struct placed {
    ggml_tensor *              t;      // the model's or the cache's tensor
    ggml_msplit_state          st;     // how it is cut over the cards (the weights' and the KV's rule, asked once when the parts are made)
    std::vector<ggml_tensor *> part;   // per card: its part
    const llama_kv_cache *     kv;     // the cache it belongs to, null: a weight or a recurrent state (all of it moves)
    size_t                     home;   // the card it lies whole on
    bool                       swapped = false;   // its parts lie in the memory of the whole tensors of its group (parts::halves)
    bool                       comes   = false;   // a weight that comes and goes in the pool (state::ram): where its part is, is asked when a graph is cut
};

using tensor_list = std::vector<std::pair<ggml_tensor *, const llama_kv_cache *>>;

// the weights, or tensors of a memory, with their parts on every card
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
    std::vector<ggml_backend_ptr>        in;             // a second queue of each card: what comes in runs beside what goes out (empty: one queue for both)
    ggml_backend_buffer_ptr              land;           // pinned host memory between two places
    parts                                w, fixed, kv;   // the weights, the states of recurrent layers, the KV
    std::vector<ggml_backend_buffer_type_t> bufts;       // each card's memory, in the order of `cards`: the model's, not the context's
    parts                                rot;            // the rotation of a quantized KV: every card has its own already
    std::map<const ggml_tensor *, const placed *> of;    // a tensor a graph reads: its placement
    std::map<const ggml_cgraph *, ggml_msplit *>  run;   // a graph: its cut over the cards
    std::set<const ggml_cgraph *>                 cut;   // the graphs whose cut is in force
    std::map<const ggml_cgraph *, std::vector<lend_cut>> need;   // what each takes of the pool
    llm_graph_result_ptr    res[2];                      // the graphs of the mode that is not in force
    llm_graph_result *      active = nullptr;
    bool on      = false;                   // the calls run on the parts
    bool off     = false;                   // tried once and refused
    bool kv_off  = false;                   // refused for this KV: a memory made again is asked again
    bool kv_made = false;                   // the KV has its parts
    struct kept { int o; std::array<int64_t, 3> shape; llm_graph_result_ptr res; };
    std::list<kept> others;                 // the cut graphs of other pass shapes, the last used first
    std::array<int64_t, 3> shape[2] = {};   // of the current graphs
    // The expert cache's state of every graph (the host chains of its bells) while another graph's is in force; nullptr: the whole layers'
    std::map<const llm_graph_result *, std::unique_ptr<void, void (*)(void *)>> chains;
    const llm_graph_result * chained = nullptr;   // the graph whose state is in force
    int     n_cut = 0;                      // cuts since the last change of place, and their time
    int64_t cut_us = 0;
    double  token_us[2] = {};               // one token of an answer on whole layers and on the parts, 0: not timed
    msplit_times ran;                       // and what the answers took since
    struct { int64_t pos = -1, t0 = 0, t1 = 0; uint32_t n = 0; bool parts = false; } now;   // the answer that runs: its last position, the calls timed on one place, the first's and the last's start
    double  way_us[4]   = {};               // the last change of place: to the parts, the KV home, the weights home, the graphs cut in between
    uint32_t said = 0;                      // the answer length whose "no" is in the log
    std::set<int> whole;                    // the layers whose KV a draft reads in place: their attention is not cut
    std::set<int> alone;                    // and those without a twin on every other card
    // --moe dense-ram=cut: the model's layers come and go in the pool. Those on a card stay whole there, and a layer in RAM is cut: each card is sent its part when a graph reads it
    bool ram = false;
    parts come;                             // --moe dense-stream: weights of a card's layers that wait in RAM for good, each card is sent its part ahead of the piece that reads it
    parts same, states;                     // memory taken once, before the pool: what every card holds whole (norms), and the recurrent states' parts
    std::vector<bool> lay;                  // which weights lay in RAM when the parts were made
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

// the state of `next` comes into force before its graph is built or runs, the one of the graph before goes to its place. Without this a kept graph's layers were served by the chains of
// the graph built last
void chains_in_force(state & s, const llm_graph_result * next) {
    if (s.chained == next) { return; }
    for (const llm_graph_result * r : { s.chained, next }) {
        auto & st = s.chains.try_emplace(r, nullptr, llama_moe_cache_tgt_state_free_fork).first->second;
        if (!st) { st.reset(llama_moe_cache_tgt_state_new_fork()); }
        llama_moe_cache_tgt_state_swap_fork(st.get());   // first: in force -> its place, an empty one comes back; second: the next one's -> in force
    }
    s.chained = next;
}
void chains_drop(state & s, const llm_graph_result * r) {
    if (s.chained == r) { chains_in_force(s, nullptr); }
    s.chains.erase(r);
}

bool one_axis(const ggml_msplit_state & st) { return st.axis >= 0 && st.axis < GGML_MAX_DIMS; }
bool copied(const ggml_msplit_state & st) { return st.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED; }
size_t row_bytes(const ggml_tensor * t);   // below
// all of a cut tensor lies on its home card h, and its part there is the tensor itself: nothing to move
bool stays(const placed & p, size_t h) {
    return p.st.axis >= 0 && p.st.axis < GGML_MAX_DIMS && p.st.ne[h] == p.t->ne[p.st.axis] && p.part[h]->buffer == p.t->buffer;
}

constexpr size_t LAND = (size_t) 32 << 20;  // the landing memory in all (32 MB at most)

struct chunk { const placed * p; int64_t r0, r1; };   // the rows (nb[1] bytes each) that go in one step

// card j's bytes of a tensor cut along one axis: fn(offset in the whole tensor, bytes), in the order they lie in the part
msplit_cut part_cut(const ggml_tensor * t, const ggml_msplit_state & st, size_t n, size_t j) {
    const int    d     = st.axis;
    const size_t total = ggml_nbytes(t);
    const bool   blk   = d == 0;   // a quantized row is cut at its blocks
    return msplit_part_cut(total, d + 1 < GGML_MAX_DIMS ? t->nb[d + 1] : total, blk ? ggml_type_size(t->type) : t->nb[d], blk ? (size_t) ggml_blck_size(t->type) : 1, st.ne, st.nr, st.n_segments, n, j);
}
template <typename F> void part_ranges(const ggml_tensor * t, const ggml_msplit_state & st, size_t n, size_t j, F fn) {
    const msplit_cut c = part_cut(t, st, n, j);
    for (size_t i = 0; i < c.count; ++i) {
        for (const msplit_piece & p : c.piece) { fn(i * c.run + p.off, p.bytes); }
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
                if (const size_t w = row_bytes(p.t); p.kv && w != row) {   // the rows of a KV in the pool lie apart, those of its copies do not: they land packed (whole_do)
                    ggml_backend_tensor_set_2d_async(be, q, at, (size_t) c.r0 * q->nb[1], w, (size_t) (c.r1 - c.r0), q->nb[1], w);
                }
                else if (set) { ggml_backend_tensor_set_async(be, q, at, (size_t) c.r0 * row, (size_t) (c.r1 - c.r0) * row); }
                else     { ggml_backend_tensor_get_async(be, q, at, (size_t) c.r0 * row, (size_t) (c.r1 - c.r0) * row); return; }
            }
        }
    };
    const auto whole_do = [&](size_t h, const chunk & c, char * at, bool set) {
        const size_t row = c.p->t->nb[1];
        if (const size_t w = row_bytes(c.p->t); c.p->kv && copied(c.p->st) && w != row) { ggml_backend_tensor_get_2d_async(s.cards[h], c.p->t, at, (size_t) c.r0 * row, w, (size_t) (c.r1 - c.r0), row, w); return; }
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
    // asked once a tensor and by reference: a copy of the cells (cells_get_fork) takes 2 ms at a million of them, 0.2 s of every change of place (Muse Glimmer 30B)
    for (uint32_t st = 0; st < p.kv->get_n_stream(); ++st) { u = std::max<int64_t>(u, p.kv->get_cells((llama_seq_id) st).used_max_p1()); }
    return std::min(p.t->ne[1], u);
}

// the bytes of a row that are the tensor's own: the next one may start farther (a KV in the pool: a row holds the cells of all layers of the card)
size_t row_bytes(const ggml_tensor * t) { return ggml_row_size(t->type, t->ne[0]); }

// the bytes a tensor holds, read from its whole place or from its parts; of a KV the rows in use
void gather(const state & s, const placed & p, bool in_parts, std::vector<uint8_t> & all) {
    if (!p.kv) {
        all.assign(ggml_nbytes(p.t), 0);
        if (in_parts) { through_ram(s, p, all, false); } else { ggml_backend_tensor_get(p.t, all.data(), 0, all.size()); }
        return;
    }
    const size_t row = row_bytes(p.t), n = (size_t) rows_in_use(p), streams = (size_t) (p.t->ne[2] * p.t->ne[3]);
    all.assign(streams * n * row, 0);
    size_t off = 0;   // of card j's columns in a row
    const bool one = in_parts && copied(p.st);   // copies: the one that is not the whole place itself
    for (size_t j = one && p.home == 0 ? 1 : 0; j < (in_parts ? s.n : 1) && n > 0; j = one ? s.n : j + 1) {
        const ggml_tensor * q = in_parts ? p.part[j] : p.t;
        if (ggml_nelements(q) == 0) { continue; }
        for (size_t st = 0; st < streams; ++st) { ggml_backend_tensor_get_2d(q, all.data() + st * n * row + off, st * q->nb[2], row_bytes(q), n, q->nb[1], row); }
        off += row_bytes(q);
    }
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
            r.push_back(std::hash<std::string_view>()({ (const char *) all.data(), all.size() }));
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

// the parts that lie in a tensor's own memory, where it lies now: the pool moves a KV, and how far its rows lie apart, as the context grows
void follow(parts & ps) {
    for (size_t g = 0; g < ps.halves.size(); ++g) {
        const halves_group & G = ps.halves[g];
        for (size_t k = 0; k < G.t.size(); ++k) {
            for (size_t j = 0; j < G.t.size(); ++j) {
                const halves_place  at   = halves_part(ps.halves, g, j, k);
                const ggml_tensor * area = at.area == HALVES_SPARE ? ps.spare[j] : ps.t[at.area].t;
                ggml_tensor *       q    = ps.t[G.t[k]].part[j];
                if (G.gaps) { std::copy(area->nb, area->nb + GGML_MAX_DIMS, q->nb); }
                q->buffer = area->buffer;
                q->data   = (char *) area->data + at.at;
            }
        }
    }
    for (placed & p : ps.t) {   // a KV that is whole on its card, alone or with copies on the others
        if (!p.kv || p.swapped || (!copied(p.st) && p.st.ne[p.home] != p.t->ne[p.st.axis])) { continue; }
        ggml_tensor * q = p.part[p.home];
        std::copy(p.t->nb, p.t->nb + GGML_MAX_DIMS, q->nb);
        q->buffer = p.t->buffer;
        q->data   = p.t->data;
    }
}

// Copies between the cards, step by step through the landing memory: while a step comes in to its cards, the next one goes out of them. area(card, number): the tensor a copy names
template <typename F> size_t cross(state & s, const std::vector<std::vector<halves_copy>> & steps, F area) {
    const auto wait = [&] { for (ggml_backend_t b : s.cards) { ggml_backend_synchronize(b); } for (auto & b : s.in) { ggml_backend_synchronize(b.get()); } };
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
            ggml_backend_tensor_set_2d_async(s.in.empty() ? s.cards[k.to] : s.in[k.to].get(), area(k.to, k.to_area), at, k.to_at, k.width, k.n, k.to_row, k.width);
            at += k.n * k.width;
        }
        bytes += at - land;
    }
    wait();
    return bytes;
}

// the tensors whose parts lie in each other's memory (parts::halves), from whole to parts or back
size_t swap_halves(state & s, parts & ps, bool to_parts) {
    for (halves_group & g : ps.halves) {   // of a KV the cells in use; with several streams all of it
        g.use = 0;
        g.stride.clear();
        for (const int i : g.t) {
            g.use = std::max(g.use, (size_t) (ps.t[i].t->ne[2] * ps.t[i].t->ne[3] == 1 ? rows_in_use(ps.t[i]) : ggml_nrows(ps.t[i].t)));
            if (g.gaps) { g.stride.push_back(ps.t[i].t->nb[1]); }
        }
    }
    return cross(s, halves_steps(ps.halves, LAND / 2, to_parts), [&](size_t card, int a) { return a == HALVES_SPARE ? ps.spare[card] : ps.t[a].t; });
}

// The copies of a tensor cut inside blocks (the states of recurrent layers); the tensors they name are added to ts. false: a part whose rows have gaps
bool block_copies(const state & s, const placed & p, bool to_parts, std::vector<ggml_tensor *> & ts, std::vector<halves_copy> & out) {
    if (p.home >= s.n || !one_axis(p.st) || std::any_of(p.part.begin(), p.part.end(), [](const ggml_tensor * q) { return !ggml_is_contiguous(q); })) { return false; }
    const int whole = (int) ts.size();
    ts.push_back(p.t);
    for (size_t j = 0; j < s.n; ++j) {
        if (p.part[j]->buffer == p.t->buffer) { continue; }   // the part is the whole tensor's own memory
        halves_blocks(part_cut(p.t, p.st, s.n, j), p.home, j, whole, (int) ts.size(), to_parts, out);
        ts.push_back(p.part[j]);
    }
    return true;
}

// the tensors of ps from their whole places to their parts or back: of a KV the rows in use
size_t move(state & s, parts & ps, bool to_parts, int which = BESIDE | SWAPPED) {
    follow(ps);
    const move_check check(s, ps, to_parts, which);
    std::vector<std::vector<chunk>> jobs(s.n);
    size_t bytes = 0;
    std::vector<uint8_t> all;
    std::vector<ggml_tensor *> ts;
    std::vector<halves_copy>   blocks;
    for (const placed & p : ps.t) {
        if (p.swapped || !(which & BESIDE) || ggml_nelements(p.t) == 0) { continue; }   // no elements: the KV of a layer without attention (LFM2)
        if (no_steps(p)) {
            if (block_copies(s, p, to_parts, ts, blocks)) { continue; }
            // shortcut: a tensor with gaps between its part's rows goes whole through ordinary RAM; its own steps once a model of this mode has large ones
            const size_t nb = ggml_nbytes(p.t);
            all.resize(nb);
            if (to_parts) { ggml_backend_tensor_get(p.t, all.data(), 0, nb); }
            through_ram(s, p, all, to_parts);
            if (!to_parts) { ggml_backend_tensor_set(p.t, all.data(), 0, nb); }
            bytes += nb;
            continue;
        }
        const size_t h = p.home;
        if (h >= s.n) { GGML_ABORT("matrix split: '%s' lies in a buffer of no card of this context", p.t->name); }
        if (stays(p, h)) { continue; }
        if (!to_parts && p.kv && copied(p.st)) { continue; }   // every card wrote the answer's rows, its own among them: nothing comes back
        const int64_t rows = ggml_nrows(p.t), step = std::max<int64_t>(1, (int64_t) (LAND / (2 * s.n) / (p.kv && copied(p.st) ? row_bytes(p.t) : p.t->nb[1]))), n = rows_in_use(p), per = p.kv ? p.t->ne[1] : rows;
        for (int64_t st = 0; st < rows && n > 0; st += per) {
            for (int64_t r = 0; r < n; r += step) { jobs[h].push_back({ &p, st + r, st + std::min(n, r + step) }); }
            bytes += (size_t) n * p.t->nb[1];
        }
    }
    copy_rows(s, jobs, to_parts);
    bytes += cross(s, halves_pack(blocks, LAND / 2), [&](size_t, int a) { return ts[a]; });
    if (which & SWAPPED) { bytes += swap_halves(s, ps, to_parts); }
    check.done();
    return bytes;
}

void all_on(placed & p, size_t n, size_t h) {
    for (size_t j = 0; j < n; ++j) { p.st.ne[j] = j == h ? p.t->ne[p.st.axis] : 0; }
    p.st.n_segments = 1; p.st.nr[0] = 1;
}
// every card's part is as large as the others', in whole bytes of a row: the tensor can change places with twins (llama-halves-fork.h)
bool even(const state & s, const placed & p) {
    bool r = !no_steps(p) && one_axis(p.st);
    for (size_t j = 0; j < s.n && r; ++j) { r = p.st.ne[j] * (int64_t) s.n == p.t->ne[p.st.axis]; }
    return r && (p.st.axis == GGML_BACKEND_SPLIT_AXIS_1 || row_bytes(p.t) % s.n == 0);
}

// The weights that change places. A layer has two units, its attention and the rest, a recurrent layer is one; a unit needs a twin on every other card: the same tensors, cut the same
// way. A unit without twins is not cut: it stays whole on its card and needs nothing beside it (s.alone: then its KV or its states neither)
// s.ram: only units that lie in RAM are cut, and nothing changes place: a twin is asked for all the same, the KV of a cut layer lies in its twin's. The number of units cut
size_t pair_weights(state & s, const llama_model & model, parts & ps) {
    const int n_layer = (int) model.hparams.n_layer();
    for (int il = 0; il < n_layer; ++il) { if ((int) model.hparams.kv_source((uint32_t) il) != il) { return 0; } }   // shortcut: layers that read another's KV would have to go together with it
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
        const size_t h = ps.t[ts.begin()->second].home;
        bool ok = h < s.n && u.first < n_layer;   // a layer behind the last is a draft's, whose context reads it whole
        std::string key = !u.second ? "rest" : ok && model.hparams.is_swa((uint32_t) u.first) ? "window attention" : "attention";   // its KV needs the twin too, and a window's is another cache
        for (const auto & [name, i] : ts) {
            const placed & p = ps.t[i];
            ok = ok && p.home == h && (even(s, p) || in_blocks(p.st)) && (!s.ram || ggml_backend_buffer_is_host(p.t->buffer));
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
            if (s.ram) { continue; }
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
        for (const auto & [name, i] : ts) { if (ps.t[i].home < s.n) { all_on(ps.t[i], s.n, ps.t[i].home); } }
    }
    return twins.size();
}

// The KV tensors that change places: any of the same shape are twins. Its cells keep their rows, the attention reads them with the gaps
void pair_kv(const state & s, parts & ps) {
    std::map<std::string, std::vector<std::vector<int>>> like;
    for (size_t i = 0; i < ps.t.size(); ++i) {
        const placed & p = ps.t[i];
        if (!p.kv || p.home >= s.n || !even(s, p)) { continue; }
        auto & l = like[format("%d %lld %lld %lld", (int) p.t->type, (long long) p.t->ne[0], (long long) p.t->ne[1], (long long) p.t->ne[2])];
        l.resize(s.n); l[p.home].push_back((int) i);
    }
    for (const auto & [key, l] : like) {
        size_t m = l[0].size();
        for (const auto & one : l) { m = std::min(m, one.size()); }
        for (size_t x = 0; x < m; ++x) {
            halves_group g;
            for (const auto & one : l) { g.t.push_back(one[x]); }
            g.rows = (size_t) ggml_nrows(ps.t[g.t[0]].t); g.row_b = row_bytes(ps.t[g.t[0]].t); g.columns = g.gaps = true;
            ps.halves.push_back(std::move(g));
        }
    }
}

tensor_list state_tensors(const llama_memory_i * m);

ggml_context_ptr card_ctx(size_t n) { ggml_init_params ip = { n * ggml_tensor_overhead(), nullptr, true }; return ggml_context_ptr(ggml_init(ip)); }

// how a weight or a memory's tensor is cut over the cards
ggml_msplit_state rule_of(state & s, const llama_model & model, const ggml_tensor * t) {
    // equal parts: a unit is cut only when every card's part is as large as the others' (even). The split of the layers is no share of a matrix: 34 and 31 layers of a 27B
    // on two 8 GB cards cut every matrix but the attention's 0.52 to 0.48, and 455 of 13638 MiB were cut
    g_meta_equal_parts_fork = true;
    ggml_msplit_state st = llama_meta_device_get_split_state(t, &s.ud);
    g_meta_equal_parts_fork = false;
    if (st.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) { st.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED; }   // no rule: a copy on every card
    if (t == model.output && t != model.tok_embd && st.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && t->ne[2] * t->ne[3] == 1) {
        // the embeddings used as the output matrix (Gemma): the rule goes by the name and copies them; as an output each card computes its share of the vocabulary
        st.axis = GGML_BACKEND_SPLIT_AXIS_1;
        for (size_t j = 0; j < s.n; ++j) { st.ne[j] = t->ne[1] * (int64_t) (j + 1) / (int64_t) s.n - t->ne[1] * (int64_t) j / (int64_t) s.n; }
    }
    return st;
}

// The parts of the tensors ts on every card: the weights' (kind 2) or a memory's (kind 1). false: a card does not hold them, or a tensor is cut in a way this mode does not move
bool make_parts(state & s, const matrix_split_ctx & c, const tensor_list & ts, parts & ps, int kind) {
    ps = parts();
    if (kind == 2) { s.alone.clear(); }
    ps.t.reserve(ts.size());
    for (const auto & [t, kv] : ts) {   // how each is cut
        const size_t home = std::find(s.bufts.begin(), s.bufts.end(), ggml_backend_buffer_get_type(t->buffer)) - s.bufts.begin();
        placed p = { t, rule_of(s, c.model, t), std::vector<ggml_tensor *>(s.n, nullptr), kv, home };
        if (p.st.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || (kv && ((p.st.axis != GGML_BACKEND_SPLIT_AXIS_0 && !copied(p.st)) || home >= s.n))) {
            LLAMA_LOG_WARN("matrix split: this mode has no parts for %s\n", t->name);
            ps = parts();
            return false;
        }
        // a draft reads this layer's KV in place, or its attention has no twin: all of its heads on the card it lies on
        const int il = attn_layer(t, c.model);
        if (one_axis(p.st) && home < s.n && (s.whole.count(il) || s.alone.count(il))) { all_on(p, s.n, home); }
        ps.t.push_back(std::move(p));
    }
    if (kind == 2) { pair_weights(s, c.model, ps); } else { pair_kv(s, ps); }
    bool ok = kind == 1 || !ps.halves.empty();   // no twins: nothing would be cut
    halves_sort(ps.halves);
    for (const halves_group & g : ps.halves) { for (const int i : g.t) { ps.t[i].swapped = true; } }
    for (const placed & p : ps.t) {   // a layer's KV in the pool: parts beside it would take the rows of the longest context
        // shortcut: copies of a latent KV (one row a token for all heads) are as long as the context: a context given by hand, until they grow with the pool's zone
        if (!p.kv || !p.t->view_src || p.swapped || copied(p.st) || p.st.ne[p.home] == p.t->ne[p.st.axis]) { continue; }
        LLAMA_LOG_WARN("matrix split: %s has no twin on every other card\n", p.t->name);
        ps = parts();
        return false;
    }
    llama_pool_who_fork(kind, kind == 2 ? "the parts of the weights" : "the parts of the KV");
    for (size_t j = 0; j < s.n && ok && halves_spare(ps.halves) > 0; ++j) {
        size_t behind = 0;   // what a card reads behind a matrix whose rows are no whole number of its kernels' steps
        for (const halves_group & g : ps.halves) {
            if (!halves_chained(g)) { continue; }
            const ggml_context_ptr one = card_ctx(1);
            const ggml_tensor * q = ggml_msplit_part_shape(one.get(), ps.t[g.t[0]].t, &ps.t[g.t[0]].st, s.n, j);
            behind = std::max(behind, ggml_backend_buft_get_alloc_size(s.bufts[j], q) - ggml_nbytes(q));
        }
        ps.spare_ctx.push_back(card_ctx(1));
        ps.spare.push_back(ggml_new_tensor_1d(ps.spare_ctx.back().get(), GGML_TYPE_I8, (int64_t) (halves_spare(ps.halves) + behind)));
        ps.spare_buf.emplace_back(ggml_backend_alloc_ctx_tensors_from_buft(ps.spare_ctx.back().get(), s.bufts[j]));
        ok = ps.spare_buf.back() != nullptr;
    }
    for (size_t j = 0; j < s.n; ++j) { ps.ctx.push_back(card_ctx(ts.size() + 1)); }
    ps.buf.resize(s.n);
    for (placed & p : ps.t) {
        const ggml_tensor * t = p.t;
        const size_t h    = p.home;
        const bool   all  = one_axis(p.st) && !in_blocks(p.st) && h < s.n && p.st.ne[h] == t->ne[p.st.axis];
        const bool   rows = p.st.axis == GGML_BACKEND_SPLIT_AXIS_1 && !in_blocks(p.st) && t->ne[2] * t->ne[3] == 1;
        const bool   same = p.st.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || p.st.axis == GGML_BACKEND_SPLIT_AXIS_NONE;
        int64_t first = 0;
        for (size_t j = 0; j < s.n; ++j) {
            ggml_tensor * q = p.part[j] = ggml_msplit_part_shape(ps.ctx[j].get(), t, &p.st, s.n, j);
            if (!p.swapped && j == h && ggml_nbytes(q) > 0 && (all || (kind == 2 && (rows || same)))) {
                // a weight's rows lie in the whole matrix already: on the card of its layer the part is that memory, as is all of a tensor that is not cut there.
                // Else a recurrent state's part is cut by columns: a copy of its own
                q->buffer = t->buffer;
                q->data   = (char *) t->data + (rows ? (size_t) first * t->nb[1] : 0);
            }
            first += q->ne[1];
        }
    }
    if (ok) { follow(ps); }
    for (const halves_group & g : ps.halves) {   // what a card reads behind a part lies in the same buffer
        if (g.gaps) { continue; }
        for (const int i : g.t) {
            for (size_t j = 0; j < s.n && ok; ++j) {
                const ggml_tensor * q = ps.t[i].part[j];
                ok = (char *) q->data + ggml_backend_buft_get_alloc_size(s.bufts[j], q) <= (char *) ggml_backend_buffer_get_base(q->buffer) + ggml_backend_buffer_get_size(q->buffer);
            }
        }
    }
    for (size_t j = 0; j < s.n && ok; ++j) {
        bool any = false;   // a card whose parts all lie in whole matrices, or are empty, needs no memory
        for (ggml_tensor * q = ggml_get_first_tensor(ps.ctx[j].get()); q; q = ggml_get_next_tensor(ps.ctx[j].get(), q)) { any = any || (q->data == nullptr && ggml_nbytes(q) > 0); }
        if (!any) { continue; }
        ps.buf[j].reset(ggml_backend_alloc_ctx_tensors_from_buft(ps.ctx[j].get(), s.bufts[j]));
        ok = ps.buf[j] != nullptr;
        if (ok && kind == 2) { ggml_backend_buffer_set_usage(ps.buf[j].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS); }
        else if (ok)         { ggml_backend_buffer_clear(ps.buf[j].get(), 0); }
    }
    llama_pool_who_fork(0, "a graph");
    if (!ok) {
        LLAMA_LOG_WARN("matrix split: %s\n", kind == 2 && ps.halves.empty() ? "no layer has a twin on every other card" : "a card did not give the memory beside the whole layers");
        ps = parts();
    }
    return ok;
}

bool in_ram(const placed & p) { return ggml_backend_buffer_is_host(p.t->buffer); }
bool whole_at_home(const placed & p) { return one_axis(p.st) && p.home < p.part.size() && p.st.ne[p.home] == p.t->ne[p.st.axis]; }

// s.ram: which weights are cut, as they lie now: those of layers in RAM that have a twin in RAM on every other card. Everything else is whole on its layer's card, and is sent there
// when a graph reads it from RAM. Takes no memory after the first call
bool make_ram_weights(state & s, const matrix_split_ctx & c) {
    for (int il = 0; il < (int) c.model.hparams.n_layer(); ++il) {
        if ((int) c.model.hparams.kv_source((uint32_t) il) != il) { LLAMA_LOG_WARN("matrix split: layer %d reads the KV of another layer\n", il); return false; }   // pair_weights cuts none of them
    }
    s.w = parts();
    s.alone.clear();
    tensor_list copies;
    const bool first = s.same.t.empty();
    size_t n_all = 0;
    for (const auto & one : c.model.tensors_by_name) {
        ggml_tensor * t = one.second;
        int il = -1;
        if (!t || !t->buffer) { continue; }
        if (sscanf(t->name, "blk.%d.", &il) != 1) { il = -1; }
        const bool host = ggml_backend_buffer_is_host(t->buffer);
        if (host && il < 0) { continue; }   // the token embeddings: the host reads its rows
        size_t home = s.n;
        for (size_t j = 0; j < s.n; ++j) { if (host ? c.model.dev_layer(il) == c.model.devices[j].dev : s.bufts[j] == ggml_backend_buffer_get_type(t->buffer)) { home = j; break; } }
        if (home == s.n) { LLAMA_LOG_WARN("matrix split: %s lies on no card of the model\n", t->name); return false; }   // a layer of the CPU
        placed p = { t, rule_of(s, c.model, t), std::vector<ggml_tensor *>(s.n, nullptr), nullptr, home };
        if (p.st.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) { if (first) { copies.push_back({ t, nullptr }); } continue; }
        if (!one_axis(p.st)) { LLAMA_LOG_WARN("matrix split: this mode has no parts for %s\n", t->name); return false; }
        p.comes = true;
        if (il < 0 || s.whole.count(attn_layer(t, c.model))) { all_on(p, s.n, home); }   // the output matrix: its other part would take the room of layers
        n_all++;
        s.w.t.push_back(std::move(p));
    }
    if (first) {   // small, the same on every card, and where they lie does not depend on the layers that come and go
        size_t bytes = 0;
        for (size_t j = 0; j < s.n; ++j) { s.same.ctx.push_back(card_ctx(copies.size() + 1)); }
        for (const auto & [t, kv] : copies) {
            placed p = { t, { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 }, {}, nullptr, 0 };
            for (size_t j = 0; j < s.n; ++j) { p.part.push_back(ggml_msplit_part_shape(s.same.ctx[j].get(), t, &p.st, s.n, j)); }
            bytes += ggml_nbytes(t);
            s.same.t.push_back(std::move(p));
        }
        llama_pool_who_fork(2, "the norms on every card");
        for (size_t j = 0; j < s.n && !copies.empty(); ++j) {
            s.same.buf.emplace_back(ggml_backend_alloc_ctx_tensors_from_buft(s.same.ctx[j].get(), s.bufts[j]));
            if (!s.same.buf.back()) { llama_pool_who_fork(0, "a graph"); s.same = parts(); return false; }
            ggml_backend_buffer_set_usage(s.same.buf.back().get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        llama_pool_who_fork(0, "a graph");
        std::vector<uint8_t> all;
        for (const placed & p : s.same.t) {
            all.resize(ggml_nbytes(p.t));
            ggml_backend_tensor_get(p.t, all.data(), 0, all.size());
            for (ggml_tensor * q : p.part) { ggml_backend_tensor_set(q, all.data(), 0, all.size()); }
        }
        LLAMA_LOG_WARN("matrix split: %zu norms and other small weights lie on every card (%.1f MiB each)\n", copies.size(), bytes / 1048576.0);
    }
    const size_t units = pair_weights(s, c.model, s.w);
    for (size_t j = 0; j < s.n; ++j) { s.w.ctx.push_back(card_ctx(n_all + 1)); }
    s.lay.clear();
    double cut_b = 0, ram_b = 0;
    for (placed & p : s.w.t) {
        const bool all = whole_at_home(p);
        s.lay.push_back(in_ram(p));
        if (in_ram(p)) { ram_b += ggml_nbytes(p.t); cut_b += all ? 0 : ggml_nbytes(p.t); }
        for (size_t j = 0; j < s.n && all; ++j) { if (j != p.home) { p.part[j] = ggml_msplit_part_shape(s.w.ctx[j].get(), p.t, &p.st, s.n, j); } }   // nothing of it on the other cards
    }
    LLAMA_LOG_WARN("matrix split: %.0f MiB of weights wait in RAM: %.0f MiB of them (%zu attentions, feed-forwards and recurrent layers) are cut, every one of %zu cards is sent its part; the rest whole to its card\n",
                   ram_b / 1048576.0, cut_b / 1048576.0, units, s.n);
    return true;
}

// the recurrent states of s.ram: a cut layer's have their parts in the memory taken once, any other's stay where they are
bool make_ram_states(state & s, const matrix_split_ctx & c) {
    if (s.states.ctx.empty()) {
        const std::set<int> whole = std::move(s.whole), alone = std::move(s.alone);
        s.whole.clear(); s.alone.clear();
        const bool ok = make_parts(s, c, state_tensors(c.memory), s.states, 1);
        s.whole = whole; s.alone = alone;
        if (!ok) { return false; }
    }
    s.fixed = parts();
    for (size_t j = 0; j < s.n; ++j) { s.fixed.ctx.push_back(card_ctx(s.states.t.size() + 1)); }
    for (placed p : s.states.t) {
        const int il = attn_layer(p.t, c.model);
        if (one_axis(p.st) && p.home < s.n && (s.whole.count(il) || s.alone.count(il))) {
            all_on(p, s.n, p.home);
            for (size_t j = 0; j < s.n; ++j) { p.part[j] = j == p.home ? p.t : ggml_msplit_part_shape(s.fixed.ctx[j].get(), p.t, &p.st, s.n, j); }
        }
        s.fixed.t.push_back(std::move(p));
    }
    return true;
}

// s.ram, while the calls run on the parts: a cut weight came to a card. The parts are made again then
bool cut_came_back(const state & s) {
    return s.ram && std::any_of(s.w.t.begin(), s.w.t.end(), [](const placed & p) { return !whole_at_home(p) && !in_ram(p); });
}
bool lies_as_before(const state & s) {
    for (size_t i = 0; i < s.w.t.size(); ++i) { if (in_ram(s.w.t[i]) != s.lay[i]) { return false; } }
    return true;
}

// the card a tensor lies on that has no parts and is no view of one that has; none: s.n
size_t lone_card(const state & s, const ggml_tensor * t) {
    if (!t->buffer || ggml_backend_buffer_is_host(t->buffer) || s.of.count(t) || (t->view_src && s.of.count(t->view_src))) { return s.n; }
    const ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    return (size_t) (std::find_if(s.cards.begin(), s.cards.end(), [&](ggml_backend_t b) { return ggml_backend_get_device(b) == dev; }) - s.cards.begin());
}

// the planner's order for a tensor a graph reads, and card j's part of it: what the cut asks (ggml-matrix-split-fork.h)
ggml_msplit_state leaf_of(const ggml_tensor * t, void * ud) {
    const state & s = *(const state *) ud;
    const auto it = s.of.find(t);
    if (it != s.of.end()) { return it->second->st; }
    ggml_msplit_state st = { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };   // a tensor in RAM: the same for every card
    // the expert cache's own (its slots and the table that names them, no tensor of the model): whole on its card, and what is made of it stays there up to the experts' result.
    // Taken for the same on every card, the table sent the cut into the experts' chain (Qwen3.6 35B: "ggml op not implemented: MOE_BELL")
    if (const size_t j = lone_card(s, t); j < s.n) { st.axis = GGML_BACKEND_SPLIT_AXIS_NONE; st.ne[j] = 1; }
    return st;
}
ggml_tensor * part_of(const ggml_tensor * t, size_t j, void * ud) {
    const state & s = *(const state *) ud;
    const auto it = s.of.find(t);
    if (it != s.of.end() && it->second->comes) {   // in RAM: no part, the cut sends each card what is its own (ggml_msplit_late)
        const placed & p = *it->second;
        return in_ram(p) ? nullptr : j == p.home ? p.t : p.part[j];
    }
    return it != s.of.end() ? it->second->part[j] : lone_card(s, t) == j ? const_cast<ggml_tensor *>(t) : nullptr;
}

// the parts changed: every graph is cut again, on the parts as they are now
void parts_changed(state & s) {
    for (auto & kv : s.run) { ggml_msplit_free(kv.second); }
    s.run.clear();
    s.cut.clear();
    s.need.clear();
    s.of.clear();
    for (const parts * ps : { &s.w, &s.same, &s.come, &s.fixed, &s.kv, &s.rot }) { for (const placed & p : ps->t) { s.of[p.t] = &p; } }
}

// the caches of a memory this mode knows; none: it stays on whole layers
std::vector<const llama_kv_cache *> caches_of(const llama_memory_i * m) {
    if (const auto * k = dynamic_cast<const llama_kv_cache *>(m))      { return { k }; }
    if (const auto * w = dynamic_cast<const llama_kv_cache_iswa *>(m)) { return { w->get_base(), w->get_swa() }; }
    if (const auto * h = dynamic_cast<const llama_memory_hybrid *>(m))      { return caches_of(h->get_mem_attn()); }
    if (const auto * x = dynamic_cast<const llama_memory_idx_iswa *>(m)) {   // sparse attention: the indexer's keys lie beside the KV
        auto r = caches_of(x->get_mem_attn());
        if (x->get_mem_idx()) { r.push_back(x->get_mem_idx()->get_cache()); }
        return r;
    }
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
    for (parts * ps : { &s.w, &s.fixed, &s.same, &s.states, &s.come }) { *ps = parts(); }
    LLAMA_LOG_WARN("matrix split: %s: every call stays on whole layers per card\n", why);
    return false;
}

// where the tensors of a list lie: all on cards, some in host memory, some nowhere yet (the pool has not placed the KV)
enum { ON_CARDS, IN_RAM, NOWHERE };
int lie(const tensor_list & ts) {
    int r = ON_CARDS;
    for (const auto & one : ts) { r = std::max(r, !one.first->buffer ? (int) NOWHERE : ggml_backend_buffer_is_host(one.first->buffer) ? (int) IN_RAM : (int) ON_CARDS); }
    return r;
}

// a memory's K and V: tensors of their own, or the layers' views of the rows that all layers of a card share in the pool (llama-kv-cache.cpp, kv_record)
tensor_list kv_tensors(const llama_memory_i * m) {
    tensor_list ts;
    const auto record = [](const ggml_tensor * t) { return strstr(t->name, "kv_record") != nullptr; };
    for (const llama_kv_cache * k : caches_of(m)) {
        k->visit_tensors_fork([&](ggml_tensor * t) { if (t->view_src ? t->src[0] == t->view_src && record(t->view_src) : !record(t)) { ts.push_back({ t, k }); } });   // else a view of one stream, or the rows
    }
    return ts;
}

tensor_list state_tensors(const llama_memory_i * m) {
    tensor_list ts;
    if (const llama_memory_recurrent * r = recurrent_of(m)) { r->visit_tensors_fork([&](ggml_tensor * t) { if (!t->view_src) { ts.push_back({ t, nullptr }); } }); }
    return ts;
}

// The rotation constants of a quantized KV: a cache has one of each size on every card that holds layers of it, so a card's part is its own. A card without one has no
// row of those layers: what stands there is never read
void find_rotations(state & s, const matrix_split_ctx & c) {
    s.rot = parts();
    for (const llama_kv_cache * k : caches_of(c.memory)) {
        std::map<int64_t, std::map<size_t, ggml_tensor *>> by_size;   // and card
        for (const auto & list : { k->get_k_rot(), k->get_v_rot() }) {
            for (ggml_tensor * t : list) { if (t) { by_size[t->ne[0]][std::find(s.bufts.begin(), s.bufts.end(), ggml_backend_buffer_get_type(t->buffer)) - s.bufts.begin()] = t; } }
        }
        for (const auto & [size, on] : by_size) {
            for (const auto & [h, t] : on) {
                placed p = { t, { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 }, std::vector<ggml_tensor *>(s.n, t), nullptr, h };
                for (size_t j = 0; j < s.n; ++j) { if (const auto it = on.find(j); it != on.end()) { p.part[j] = it->second; } }
                s.rot.t.push_back(std::move(p));
            }
        }
    }
}

// the weights' parts go: the next change to the parts makes them again
void drop_weights(matrix_split_ctx & c, state & s) {
    matrix_merge_fork(c, true);
    s.w = parts();
    s.fixed = parts();
    s.come = parts();
    s.cards.clear();
    s.in.clear();
    parts_changed(s);
}

// the parts of the weights and of the recurrent states, and their memory beside the whole matrices
bool make_weights(matrix_split_ctx & c, state & s) {
    const int64_t t0 = ggml_time_us();
    s.n = c.model.devices.size();
    if (s.n < 2 || c.backends.size() < s.n + 1) { return refuse(s, "one card"); }
    if (!llm_arch_supports_sm_tensor(c.model.arch)) { return refuse(s, "no rules how this model's matrices are cut"); }   // MiniMax-01: a rule for heads its layers do not have, divide by zero
    // the model's cards in the model's order: the context has the card with the fastest link first (a PC whose first card sits in the slow slot kept whole layers)
    std::vector<ggml_backend_t> cards;
    s.bufts.clear();
    for (const auto & d : c.model.devices) {
        const auto it = std::find_if(c.backends.begin(), c.backends.end(), [&](ggml_backend_t b) { return ggml_backend_get_device(b) == d.dev; });
        if (it == c.backends.end()) { return refuse(s, "a card of the model is not in the context"); }
        cards.push_back(*it);
        s.bufts.push_back(c.bufts[it - c.backends.begin()]);
    }
    if (caches_of(c.memory).empty()) { return refuse(s, "a memory without a KV cache"); }
    s.ud.n_devices = s.n; s.ud.model = &c.model;
    if (!s.land) {
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(c.model.devices[0].dev);
        s.land.reset(ggml_backend_buft_alloc_buffer(host ? host : ggml_backend_cpu_buffer_type(), LAND));
    }
    const tensor_list st = state_tensors(c.memory);
    if (lie(st) != ON_CARDS) { return refuse(s, "states of recurrent layers lie in RAM"); }
    const char * way = llama_moe_get_opt("dense-ram");
    s.ram = way && strcmp(way, "cut") == 0;
    tensor_list ts, waits;
    const char * ds = llama_moe_get_opt("dense-stream");
    const bool stream = ds && strcmp(ds, "0") != 0;
    // experts in RAM: the cache runs them on their layer's card, so the router and the projections into and out of them stay whole there too (lone_card), without a copy on the others
    const bool streams = std::any_of(c.model.tensors_by_name.begin(), c.model.tensors_by_name.end(), [](const auto & o) {
        return o.second && o.second->buffer && strstr(o.second->name, "_exps") && ggml_backend_buffer_is_host(o.second->buffer); });
    for (const auto & one : c.model.tensors_by_name) {
        ggml_tensor * t = one.second;
        if (!t || !t->buffer || s.ram || (streams && !(stream && ggml_backend_buffer_is_host(t->buffer)) && (strstr(t->name, ".ffn_routed_") || strstr(t->name, ".ffn_gate_inp")))) { continue; }
        if (!ggml_backend_buffer_is_host(t->buffer)) { ts.push_back({ t, nullptr }); continue; }
        int il = -1;
        if (sscanf(t->name, "blk.%d.", &il) == 1 && !strstr(t->name, "_exps") && ggml_backend_dev_is_gpu(c.model.dev_layer(il))) {
            if (!stream) { return refuse(s, "a layer's matrices lie in RAM"); }
            waits.push_back({ t, nullptr });
        }   // the layer comes and goes
    }
    if (!s.land || (s.ram && !(make_ram_weights(s, c) && make_ram_states(s, c)))) { return refuse(s, "no parts of the weights in RAM"); }
    if (!s.ram && !make_parts(s, c, ts, s.w, 2)) { return refuse(s, "no parts of the weights"); }
    if (!s.ram && !make_parts(s, c, st, s.fixed, 1)) { return refuse(s, "no parts of the weights"); }
    s.come = parts();
    for (const auto & one : waits) {   // behind make_parts: it says which layers have no twin
        ggml_tensor * t = one.first;
        int il = -1;
        sscanf(t->name, "blk.%d.", &il);
        size_t home = 0;
        while (home < s.n && c.model.dev_layer(il) != c.model.devices[home].dev) { ++home; }
        if (home == s.n) { return refuse(s, "a layer in RAM belongs to no card of the model"); }
        placed p = { t, rule_of(s, c.model, t), std::vector<ggml_tensor *>(s.n, nullptr), nullptr, home };
        if (strstr(t->name, ".ffn_routed_")) {   // into and out of the experts, which run on their layer's card
            p.st = { GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1 };
            p.st.ne[home] = 1;
        } else if (const int al = attn_layer(t, c.model); one_axis(p.st) && (s.whole.count(al) || s.alone.count(al))) { all_on(p, s.n, home); }
        p.comes = true;
        s.come.t.push_back(std::move(p));
    }
    s.cards = cards;
    s.host = c.backends.back();
    s.in.clear();
    if (const char * q = llama_moe_get_opt("split-queues"); !q || atoi(q) != 1) {   // 22 GB/s of the 23 two cards on one PCIe root give, 17 with one queue (two RTX 3090)
        for (ggml_backend_t b : s.cards) { s.in.emplace_back(ggml_backend_dev_init(ggml_backend_get_device(b), nullptr)); }
        if (std::any_of(s.in.begin(), s.in.end(), [](const ggml_backend_ptr & b) { return !b; })) { s.in.clear(); }
    }
    parts_changed(s);
    if (s.ram) { return true; }
    const size_t b = move(s, s.w, true, BESIDE);   // once, now; the others change places with every change of mode
    std::string own, kept;
    size_t paired = 0;
    for (size_t j = 0; j < s.n; ++j) {
        size_t o = 0;
        for (const parts * ps : { &s.w, &s.fixed }) {
            if (j < ps->buf.size() && ps->buf[j])  { o += ggml_backend_buffer_get_size(ps->buf[j].get()); }
            if (j < ps->spare_buf.size())          { o += ggml_backend_buffer_get_size(ps->spare_buf[j].get()); }
        }
        own += format("%s%.0f", j ? " + " : "", o / 1048576.0);
    }
    for (const halves_group & g : s.w.halves) { paired += g.t.size() * g.rows * g.row_b; }
    for (const int il : s.whole) { kept += (kept.empty() ? "; a draft reads the KV of layers " : ", ") + std::to_string(il); }
    if (!s.alone.empty()) { kept += format("%s%zu layers have no twin on the other cards", kept.empty() ? "; " : " and ", s.alone.size()); }
    LLAMA_LOG_WARN("matrix split: %zu weight tensors and %zu states have parts on %zu cards: %s MiB beside the whole layers (%.0f MiB filled), %.0f MiB change place for an answer, %.2f s%s%s\n",
                   s.w.t.size(), s.fixed.t.size(), s.n, own.c_str(), b / 1048576.0, paired / 1048576.0, (ggml_time_us() - t0) / 1e6, kept.c_str(),
                   kept.empty() ? "" : ": their attention stays whole on their card");
    return true;
}

state * on_parts(const void * key) { const auto it = g_state.find(key); return it != g_state.end() && it->second.on ? &it->second : nullptr; }

}   // namespace

bool matrix_split_on_fork(const void * key) { return on_parts(key) != nullptr; }

void matrix_split_time_fork(const void * key, bool parts, double us) { if (const auto it = g_state.find(key); it != g_state.end()) { it->second.token_us[parts] = us; } }

void matrix_split_call_fork(const void * key, int64_t pos) {
    const auto it = g_state.find(key);
    if (it == g_state.end()) { return; }
    state & s = it->second;
    const int64_t t = ggml_time_us();
    if (pos >= 0 && pos == s.now.pos + 1) {
        // the time from call to call is a token of the place in force now; a change of place lies in the call before, so the count starts behind it
        if (s.now.n == 0 || s.now.parts != s.on) { s.now.parts = s.on; s.now.n = 0; s.now.t0 = t; }
        s.now.n++;
        s.now.t1 = t;
    } else {
        // the answer before has ended. One shorter than the change of place decides nothing
        if (s.now.n > 1 && (double) (s.now.t1 - s.now.t0) > s.way_us[0] + s.way_us[1] + s.way_us[2] + s.way_us[3]) {
            s.ran.ran(s.now.parts, (double) s.now.pos, (double) (s.now.t1 - s.now.t0) / (s.now.n - 1));
            s.said = 0;
        }
        s.now.n = 0;
    }
    s.now.pos = pos;
}

bool matrix_split_pays_fork(const void * key, uint32_t tokens) {
    const auto it = g_state.find(key);
    if (it == g_state.end() || it->second.w_on || it->second.off) { return true; }   // the weights lie in parts already, or never will
    state & s = it->second;
    const double cells = (double) std::max<int64_t>(0, s.now.pos), whole = s.ran.at(false, cells, s.token_us[0]), parts = s.ran.at(true, cells, s.token_us[1]);
    // shortcut: a draft's round answers several tokens with one call, so it saves less a token than this counts; take the calls once drafts run on the parts by default
    const double both = s.way_us[0] + s.way_us[1] + s.way_us[2] + s.way_us[3];
    const bool   r    = msplit_pays(tokens, whole, parts, both);
    if (tokens > 0 && whole > 0.0 && parts > 0.0 && (r || s.said != tokens)) {
        LLAMA_LOG_WARN("DECISION answer_split: %s: an answer of %u tokens saves %.2f s on the matrices' parts (a token %.2f ms, %.2f on whole layers; timed at the start %.2f and %.2f), the change of place takes %.2f s both ways\n",
                       r ? "on" : "off", tokens, tokens * (whole - parts) / 1e6, parts / 1e3, whole / 1e3, s.token_us[1] / 1e3, s.token_us[0] / 1e3, both / 1e6);
        s.said = r ? 0 : tokens;
    }
    return r;
}

void matrix_split_draft_reads_fork(const void * key, int il) {
    if (il < 0) { g_draft_reads.erase(key); } else { g_draft_reads[key].insert(il); }
}

void matrix_split_prepare_fork(matrix_split_ctx & c) {
    state & s = g_state[c.key];
    s.whole = g_draft_reads[c.key];
    if (s.cards.empty() && !s.off && c.memory) { make_weights(c, s); }
}

bool matrix_split_fork(matrix_split_ctx & c, bool & fresh) {
    state & s = g_state[c.key];
    fresh = false;
    if (const std::set<int> & whole = g_draft_reads[c.key]; s.whole != whole) {   // a draft came or went: the parts are made again
        drop_weights(c, s);
        matrix_split_drop_kv_fork(c);
        s.whole = whole;
    }
    if (s.ram && !s.cards.empty() && (s.on ? cut_came_back(s) : !lies_as_before(s))) {   // layers came or left: which are cut, and whose KV with them, is decided again
        matrix_merge_fork(c, true);
        matrix_split_drop_kv_fork(c, false);
        if (!make_ram_weights(s, c) || !make_ram_states(s, c)) { return refuse(s, "no parts of the weights in RAM"); }
        parts_changed(s);
    }
    if (s.on) { return true; }
    if (s.off || s.kv_off || !c.memory) { return false; }
    if (s.cards.empty() && !make_weights(c, s)) { return false; }
    if (!s.kv_made) {
        const tensor_list kv = kv_tensors(c.memory);
        const int where = lie(kv);
        if (where == NOWHERE) { return false; }
        const char * why = where == IN_RAM ? "the KV lies in RAM" : (!s.fixed.ctx.empty() || (s.ram ? make_ram_states(s, c) : make_parts(s, c, state_tensors(c.memory), s.fixed, 1))) && make_parts(s, c, kv, s.kv, 1) ? nullptr :
                           "the cards do not hold the KV's parts";
        if (why) {
            s.kv_off = true;
            LLAMA_LOG_WARN("matrix split: %s: whole layers per card with this context\n", why);
            return false;
        }
        find_rotations(s, c);
        s.kv_made = true;
        parts_changed(s);
        fresh = true;
    }
    ggml_backend_sched_synchronize(c.sched.get());
    const int64_t t1 = ggml_time_us();
    const size_t moved = move(s, s.kv, true) + move(s, s.fixed, true);
    const int64_t t2 = ggml_time_us();
    const size_t swapped = s.w_on ? 0 : move(s, s.w, true, SWAPPED);
    const int64_t t3 = ggml_time_us();
    s.w_on = true;
    if (!s.res[0]) { for (int o = 0; o < 2; ++o) { s.res[o] = std::make_unique<llm_graph_result>(c.res[o]->get_max_nodes()); } }
    for (int o = 0; o < 2; ++o) { std::swap(c.res[o], s.res[o]); }
    std::swap(c.active, s.active);
    if (fresh) { c.active = nullptr; }
    s.on = true;
    if (swapped > 0) { s.way_us[0] = (double) (t3 - t1); }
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
        chains_in_force(s, nullptr);
        moved = move(s, s.kv, false) + move(s, s.fixed, false);
        for (int o = 0; o < 2; ++o) { std::swap(c.res[o], s.res[o]); }
        std::swap(c.active, s.active);
        c.active = nullptr;   // the scheduler was reset for the parts' graphs: the whole layers' graph is placed again
        s.on = false;
        s.way_us[1] = (double) (ggml_time_us() - t0);
        s.way_us[3] = (double) s.cut_us;
    }
    const int64_t t1 = ggml_time_us();
    const size_t swapped = weights ? move(s, s.w, false, SWAPPED) : 0;
    if (weights) { s.w_on = false; s.way_us[2] = (double) (ggml_time_us() - t1); }
    if (moved + swapped > 0) {
        LLAMA_LOG_WARN("matrix split: whole layers per card again: %.0f MiB of KV and %.0f MiB of weights in %.1f ms; %d graphs cut for the answer, %.0f ms\n", moved / 1048576.0, swapped / 1048576.0,
                       (ggml_time_us() - t0) / 1e3, s.n_cut, s.cut_us / 1e3);
    }
    s.n_cut = 0; s.cut_us = 0;
}

void matrix_split_drop_kv_fork(matrix_split_ctx & c, bool states) {
    const auto it = g_state.find(c.key);
    if (it == g_state.end()) { return; }
    matrix_merge_fork(c, false);
    state & s = it->second;
    s.active  = nullptr;
    s.kv_off  = false;
    s.kv_made = false;
    s.kv      = parts();
    if (states) { s.fixed = parts(); s.states = parts(); }
    s.rot     = parts();
    parts_changed(s);   // the graphs' cuts point at the KV's parts
}

void matrix_split_free_fork(matrix_split_ctx & c) {
    if (const auto it = g_state.find(c.key); it != g_state.end()) {   // the memory goes with the context: only the weights, which the model keeps, come back to their whole places
        ggml_backend_sched_synchronize(c.sched.get());
        it->second.kv = parts(); it->second.fixed = parts(); it->second.states = parts();
    }
    matrix_merge_fork(c, true);
    matrix_split_drop_kv_fork(c);
    g_state.erase(c.key);
    g_draft_reads.erase(c.key);
}

void matrix_split_pick_fork(const void * key, int o, const std::array<int64_t, 3> & shape, llm_graph_result_ptr & cur, llm_graph_result *& active, uint32_t n_users) {
    state * sp = on_parts(key);
    if (!sp) { return; }
    state & s = *sp;
    if (!active) { s.cut.clear(); }   // what stopped the current graph from running again (a KV that moved, another sampler) holds for the others too
    if (s.shape[o] != shape) {
        const auto drop = [&](const llm_graph_result_ptr & res) {
            const auto old = s.run.find(res->get_gf());
            if (old != s.run.end()) { s.cut.erase(old->first); s.need.erase(old->first); ggml_msplit_free(old->second); s.run.erase(old); }
            chains_drop(s, res.get());
        };
        const auto it = std::find_if(s.others.begin(), s.others.end(), [&](const state::kept & k) { return k.o == o && k.shape == shape; });
        llm_graph_result_ptr next;
        if (it != s.others.end()) { next = std::move(it->res); s.others.erase(it); }
        if (s.shape[o][0] > (int64_t) GGML_BELL_WIDE_TOK * n_users) {   // longer than any round of the users' drafts: a prompt's pass, whose length does not come again. Only its memory would stay
            drop(cur);
        } else {
            const uint32_t nodes = cur->get_max_nodes();
            s.others.push_front({ o, s.shape[o], std::move(cur) });
            if (!next) { next = std::make_unique<llm_graph_result>(nodes); }
        }
        if (next) { cur = std::move(next); }
        s.shape[o] = shape;
        // shortcut: 8 shapes a user, more than the lengths a draft's round takes; from the draft's own limit once a longer one is worth it
        while (s.others.size() > (size_t) 8 * n_users) { drop(s.others.back().res); s.others.pop_back(); }
    }
    active = s.cut.count(cur->get_gf()) ? cur.get() : nullptr;
    chains_in_force(s, cur.get());
}

bool matrix_split_cut_fork(const void * key, ggml_cgraph * gf, const std::vector<matrix_split_place> & pool) {
    state * sp = on_parts(key);
    if (!sp) { return false; }
    state & s = *sp;
    ggml_msplit *& m = s.run[gf];
    if (!m) {
        m = ggml_msplit_new(s.cards.data(), s.n, s.host, leaf_of, part_of, &s);
        const char * dp = llama_moe_get_opt("dense-prefetch");
        ggml_msplit_late(m, s.ram || !s.come.t.empty());
        ggml_msplit_late_ahead(m, (s.ram || !s.come.t.empty()) && !(dp && atoi(dp) == 0));
    }
    s.cut.erase(gf);
    if (cut_came_back(s)) { LLAMA_LOG_ERROR("matrix split: a cut matrix came to a card while a graph was cut\n"); return false; }
    const int64_t t0 = ggml_time_us();
    follow(s.kv);   // the pool may have moved the KV since the cut before
    for (const matrix_split_place & p : pool) {
        for (size_t j = 0; j < s.n; ++j) { if (ggml_backend_get_device(s.cards[j]) == p.dev) { ggml_msplit_place(m, j, p.buf, p.off, p.cap); } }
    }
    if (!ggml_msplit_cut(m, gf)) { return false; }
    std::vector<lend_cut> & need = s.need[gf];
    need.clear();
    for (size_t j = 0; j < s.n && !pool.empty(); ++j) {
        need.push_back({ ggml_backend_get_device(s.cards[j]), ggml_msplit_peak(m, j), ggml_msplit_scratch(m, j) });
    }
    s.cut.insert(gf);
    s.n_cut++; s.cut_us += ggml_time_us() - t0;
    static int said = 0;
    if (said++ < 4) {
        LLAMA_LOG_WARN("matrix split: a graph of %d nodes cut over %zu cards in %.1f ms: %d pieces a card, %d sums\n", ggml_graph_n_nodes(gf), s.n, (ggml_time_us() - t0) / 1e3,
                       ggml_msplit_n_pieces(m), ggml_msplit_n_sums(m));
    }
    return true;
}

const std::vector<lend_cut> & matrix_split_need_fork(const void * key, const ggml_cgraph * gf) { return g_state.at(key).need.at(gf); }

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
