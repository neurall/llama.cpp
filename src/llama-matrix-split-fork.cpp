// fork: matrix split by pass, see llama-matrix-split-fork.h
#include "llama-matrix-split-fork.h"

#include "llama-fork.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-model.h"
#include "ggml-backend.h"

#include <algorithm>
#include <map>
#include <memory>

extern "C" {   // ggml-backend-meta.cpp, ggml-backend-impl.h: declared here, no header edit
    GGML_API ggml_backend_t       ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index);
    typedef const struct ggml_tensor * (*ggml_backend_meta_whole_t)(const struct ggml_tensor * t, void * ud);
    GGML_API void                 ggml_backend_meta_whole_fork(ggml_backend_meta_whole_t whole, void * ud);
    GGML_API void                 ggml_backend_meta_alias_fork(const struct ggml_tensor * t, const struct ggml_tensor * parts);
    GGML_API struct ggml_tensor * ggml_backend_meta_part_fork(const struct ggml_tensor * t, size_t j, struct ggml_backend_meta_split_state * st);
}
void llama_pool_who_fork(int kind, const char * who);   // llama-moecache-fork.cpp: what the next allocation is for (1 a KV, 2 weights, 0 a graph)

namespace {

struct placed {
    ggml_tensor *          t;       // the model's or the cache's tensor: it points at one of the two
    ggml_tensor            whole;   // its place on the card of its layer
    ggml_tensor *          parts;   // its place on all cards
    const llama_kv_cache * kv;      // the cache it belongs to, null: a weight
};

struct state {
    llama_meta_device_get_split_state_userdata ud = {};
    size_t                  n = 0;          // cards
    ggml_backend_ptr        be;             // runs a graph's parts on the cards and merges what they add up to
    ggml_backend_buffer_ptr land;           // pinned host memory between two places
    ggml_context_ptr        w_ctx,  kv_ctx;
    ggml_backend_buffer_ptr w_buf,  kv_buf;
    std::vector<placed>     w,      kv;
    ggml_backend_sched_ptr  sched;          // of the mode that is not in force
    llm_graph_result_ptr    res[2];
    llm_graph_result *      active = nullptr;
    bool on     = false;                    // the tensors point at the parts
    bool off    = false;                    // tried once and refused
    bool kv_off = false;                    // refused for this KV: a memory made again is asked again
};
std::map<const void *, state> g_state;      // a context's calls come from one thread

constexpr size_t LAND = (size_t) 32 << 20;  // the landing memory in all (user 2026-12-08: 32 MB at most)

struct chunk { const placed * p; int64_t r0, r1; };   // the rows (nb[1] bytes each) that go in one step

// rows of a tensor between its whole place and its parts, a step on every home card at a time; while the second half of a step runs, the first half of the next one does
void copy_rows(state & s, const std::vector<ggml_backend_t> & home, const std::vector<std::vector<chunk>> & jobs, bool to_parts) {
    const size_t H = jobs.size(), slice = LAND / (2 * H);
    char * land = (char *) ggml_backend_buffer_get_base(s.land.get());
    size_t steps = 0;
    for (const auto & j : jobs) { steps = std::max(steps, j.size()); }
    const auto parts_do = [&](const chunk & c, char * at, bool set) {
        const size_t row = c.p->whole.nb[1];
        size_t  off = 0;   // of card j's columns in a row (cut by columns)
        int64_t a   = 0;   // card j's first row (cut by rows)
        for (size_t j = 0; j < s.n; ++j) {
            ggml_backend_t be = ggml_backend_meta_simple_backend(s.be.get(), j);
            ggml_backend_meta_split_state st;
            ggml_tensor * q = ggml_backend_meta_part_fork(c.p->parts, j, &st);
            const bool in_place = q->buffer == c.p->whole.buffer;   // the part is the whole matrix's own rows
            if (st.axis == GGML_BACKEND_SPLIT_AXIS_0) {
                if (q->ne[0] > 0) {
                    const size_t w = q->nb[1];
                    if (set) { ggml_backend_tensor_set_2d_async(be, q, at + off, (size_t) c.r0 * w, w, (size_t) (c.r1 - c.r0), w, row); }
                    else     { ggml_backend_tensor_get_2d_async(be, q, at + off, (size_t) c.r0 * w, w, (size_t) (c.r1 - c.r0), w, row); }
                    off += w;
                }
            } else if (st.axis == GGML_BACKEND_SPLIT_AXIS_1) {
                const msplit_rows r = msplit_rows_in(c.r0, c.r1, a, a + q->ne[1]);
                if (r.n > 0 && !in_place) {
                    char * d = at + (size_t) (r.first - c.r0) * row;
                    if (set) { ggml_backend_tensor_set_async(be, q, d, (size_t) (r.first - a) * row, (size_t) r.n * row); }
                    else     { ggml_backend_tensor_get_async(be, q, d, (size_t) (r.first - a) * row, (size_t) r.n * row); }
                }
                a += q->ne[1];
            } else if (!in_place && (st.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || st.ne[j] != 0)) {   // a copy on every card, or all of it on one
                if (set) { ggml_backend_tensor_set_async(be, q, at, (size_t) c.r0 * row, (size_t) (c.r1 - c.r0) * row); }
                else     { ggml_backend_tensor_get_async(be, q, at, (size_t) c.r0 * row, (size_t) (c.r1 - c.r0) * row); return; }
            }
        }
    };
    const auto whole_do = [&](size_t h, const chunk & c, char * at, bool set) {
        const size_t row = c.p->whole.nb[1];
        ggml_tensor w = c.p->whole;
        if (set) { ggml_backend_tensor_set_async(home[h], &w, at, (size_t) c.r0 * row, (size_t) (c.r1 - c.r0) * row); }
        else     { ggml_backend_tensor_get_async(home[h], &w, at, (size_t) c.r0 * row, (size_t) (c.r1 - c.r0) * row); }
    };
    const auto wait_whole = [&] { for (ggml_backend_t b : home) { ggml_backend_synchronize(b); } };
    const auto wait_parts = [&] { ggml_backend_synchronize(s.be.get()); };
    for (size_t i = 0; i < steps; ++i) {
        char * at = land + (i % 2) * H * slice;
        for (size_t h = 0; h < H; ++h) { if (i < jobs[h].size()) { if (to_parts) { whole_do(h, jobs[h][i], at + h * slice, false); } else { parts_do(jobs[h][i], at + h * slice, false); } } }
        if (to_parts) { wait_whole(); wait_parts(); } else { wait_parts(); wait_whole(); }   // this step has landed, the one before has left: its half is free for the next
        for (size_t h = 0; h < H; ++h) { if (i < jobs[h].size()) { if (to_parts) { parts_do(jobs[h][i], at + h * slice, true); } else { whole_do(h, jobs[h][i], at + h * slice, true); } } }
    }
    wait_parts(); wait_whole();
}

// the first n(p) rows of each stream of the tensors in ps (n: SIZE_MAX all), cut into steps by home card
size_t move(state & s, const matrix_split_ctx & c, const std::vector<placed> & ps, bool to_parts) {
    std::vector<ggml_backend_t> home(c.backends.begin(), c.backends.begin() + s.n);
    std::vector<std::vector<chunk>> jobs(s.n);
    std::map<const llama_kv_cache *, int64_t> used;
    size_t bytes = 0;
    std::vector<uint8_t> one;
    for (const placed & p : ps) {
        if (p.whole.view_src) { continue; }
        ggml_backend_meta_split_state sp;
        (void) ggml_backend_meta_part_fork(p.parts, 0, &sp);
        if (sp.axis == GGML_BACKEND_SPLIT_AXIS_2 || sp.axis == GGML_BACKEND_SPLIT_AXIS_3 || sp.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || sp.n_segments != 1 || sp.nr[0] != 1 ||
                (sp.axis == GGML_BACKEND_SPLIT_AXIS_1 && p.whole.ne[2] * p.whole.ne[3] != 1)) {
            // shortcut: a fused or a three-dimensional tensor goes whole through ordinary RAM; its own steps once a model of this mode has large ones
            const size_t nb = ggml_nbytes(&p.whole);
            one.resize(nb);
            ggml_backend_tensor_get(to_parts ? &p.whole : p.parts, one.data(), 0, nb);
            ggml_tensor w = p.whole;
            ggml_backend_tensor_set(to_parts ? p.parts : &w, one.data(), 0, nb);
            bytes += nb;
            continue;
        }
        const size_t h = std::find(c.bufts.begin(), c.bufts.end(), ggml_backend_buffer_get_type(p.whole.buffer)) - c.bufts.begin();
        const int64_t rows = ggml_nrows(&p.whole), step = std::max<int64_t>(1, (int64_t) (LAND / (2 * s.n) / p.whole.nb[1]));
        int64_t n = rows, per = rows;   // a weight: all
        if (p.kv) {
            if (!used.count(p.kv)) { int64_t u = 0; for (const auto & cells : p.kv->cells_get_fork()) { u = std::max<int64_t>(u, cells.used_max_p1()); } used[p.kv] = u; }
            per = p.whole.ne[1]; n = std::min(per, used[p.kv]);
        }
        for (int64_t st = 0; st < rows && n > 0; st += per) {
            for (int64_t r = 0; r < n; r += step) { jobs[h].push_back({ &p, st + r, st + std::min(n, r + step) }); }
            bytes += (size_t) n * p.whole.nb[1];
        }
    }
    copy_rows(s, home, jobs, to_parts);
    static const bool check = [] { const char * o = llama_moe_get_opt("split-by-pass"); return o && atoi(o) == 2; }();
    if (check) {   // --moe split-by-pass=2: both places read back and compared, byte for byte
        size_t wrong = 0, n_t = 0;
        std::vector<uint8_t> a, b;
        for (const placed & p : ps) {
            if (p.whole.view_src) { continue; }
            const size_t nb = p.kv ? (size_t) std::min<int64_t>(p.whole.ne[1], used[p.kv]) * p.whole.nb[1] : ggml_nbytes(&p.whole);   // a KV: the first stream's rows in use
            if (nb == 0) { continue; }
            a.resize(nb); b.resize(nb);
            ggml_backend_tensor_get(&p.whole, a.data(), 0, nb);
            ggml_backend_tensor_get(p.parts,  b.data(), 0, nb);
            n_t++;
            if (a != b) { if (wrong++ < 4) { LLAMA_LOG_ERROR("matrix split check: %s: its parts do not hold what the whole tensor holds\n", p.t->name); } }
        }
        LLAMA_LOG_WARN("matrix split check: %zu tensors %s, %zu wrong\n", n_t, to_parts ? "whole -> parts" : "parts -> whole", wrong);
    }
    return bytes;
}

void point(std::vector<placed> & ps, bool parts) {
    for (placed & p : ps) { p.t->buffer = parts ? p.parts->buffer : p.whole.buffer; p.t->data = parts ? p.parts->data : p.whole.data; }
}

// the parts of the tensors ts, one set on all cards; false: a card does not hold its part
bool make_parts(state & s, const std::vector<std::pair<ggml_tensor *, const llama_kv_cache *>> & ts, ggml_context_ptr & ctx, ggml_backend_buffer_ptr & buf, std::vector<placed> & out,
                int kind, const char * who) {
    ggml_init_params ip = { (ts.size() + 1) * ggml_tensor_overhead(), nullptr, true };
    ctx.reset(ggml_init(ip));
    std::map<const ggml_tensor *, ggml_tensor *> of;            // a tensor: its parts' tensor
    std::map<const ggml_tensor *, const ggml_tensor *> back;    // and back
    for (const auto & [t, kv] : ts) {
        ggml_tensor * p = t->view_src ? ggml_view_4d(ctx.get(), of.at(t->view_src), t->ne[0], t->ne[1], t->ne[2], t->ne[3], t->nb[1], t->nb[2], t->nb[3], t->view_offs)
                                      : ggml_new_tensor(ctx.get(), t->type, GGML_MAX_DIMS, t->ne);
        ggml_set_name(p, t->name);
        of[t] = p; back[p] = t;
    }
    if (kind == 2) {   // a weight's rows lie in the whole matrix already. A KV's part is cut by columns: a copy of its own
        ggml_backend_meta_whole_fork([](const ggml_tensor * p, void * ud) { return ((const decltype(back) *) ud)->at(p); }, &back);
    }
    llama_pool_who_fork(kind, who);
    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_get_default_buffer_type(s.be.get())));
    llama_pool_who_fork(0, "a graph");
    ggml_backend_meta_whole_fork(nullptr, nullptr);
    if (!buf) { ctx.reset(); return false; }
    if (kind == 2) { ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS); }
    else           { ggml_backend_buffer_clear(buf.get(), 0); }   // a cell no text has used is masked, not skipped: what it holds must be a number
    out.clear();
    out.reserve(ts.size());
    for (const auto & [t, kv] : ts) {
        ggml_backend_meta_alias_fork(t, of[t]);
        out.push_back({ t, *t, of[t], kv });
    }
    return true;
}

// the caches of a memory this mode knows; none: it stays on whole layers
std::vector<const llama_kv_cache *> caches_of(const llama_memory_i * m) {
    if (const auto * k = dynamic_cast<const llama_kv_cache *>(m))      { return { k }; }
    if (const auto * w = dynamic_cast<const llama_kv_cache_iswa *>(m)) { return { w->get_base(), w->get_swa() }; }
    return {};
}

bool refuse(state & s, const char * why) {
    s.off = true;
    s.w_buf.reset(); s.w_ctx.reset(); s.w.clear();
    LLAMA_LOG_WARN("matrix split: %s: every call stays on whole layers per card\n", why);
    return false;
}

}   // namespace

ggml_backend_sched_t matrix_split_whole_sched_fork(const void * key, ggml_backend_sched_t now) {
    const auto it = g_state.find(key);
    return it != g_state.end() && it->second.on ? it->second.sched.get() : now;
}

bool matrix_split_on_fork(const void * key) { const auto it = g_state.find(key); return it != g_state.end() && it->second.on; }

bool matrix_split_fork(matrix_split_ctx & c, bool & fresh) {
    state & s = g_state[c.key];
    fresh = false;
    if (s.on) { return true; }
    if (s.off || s.kv_off || !c.memory) { return false; }
    const int64_t t0 = ggml_time_us();
    if (!s.be) {   // once a context: the parts of the weights
        std::vector<ggml_backend_dev_t> cards;
        for (const llama_device & d : c.model.devices) { cards.push_back(d.dev); }
        s.n = cards.size();
        if (s.n < 2 || c.backends.size() < s.n) { return refuse(s, "one card"); }
        for (size_t j = 0; j < s.n; ++j) { if (ggml_backend_get_device(c.backends[j]) != cards[j]) { return refuse(s, "the context's cards are not the model's"); } }
        if (caches_of(c.memory).empty()) { return refuse(s, "a memory with recurrent states"); }
        s.ud.n_devices = s.n; s.ud.model = &c.model;
        s.be.reset(ggml_backend_dev_init(ggml_backend_meta_device(cards.data(), cards.size(), llama_meta_device_get_split_state, &s.ud), nullptr));
        if (!s.be) { return refuse(s, "the cards' backends did not start"); }
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(cards[0]);
        s.land.reset(ggml_backend_buft_alloc_buffer(host ? host : ggml_backend_cpu_buffer_type(), LAND));
        std::vector<std::pair<ggml_tensor *, const llama_kv_cache *>> ts;
        for (const auto & kv : c.model.tensors_by_name) {
            ggml_tensor * t = kv.second;
            if (t && t->buffer && !ggml_backend_buffer_is_host(t->buffer)) { ts.push_back({ t, nullptr }); }
        }
        if (!s.land || !make_parts(s, ts, s.w_ctx, s.w_buf, s.w, 2, "the parts of the weights")) { return refuse(s, "the cards do not hold the parts beside the whole layers"); }
        const size_t b = move(s, c, s.w, true);
        LLAMA_LOG_WARN("matrix split: %zu weight tensors (%.0f MiB) also lie in parts on %zu cards, %.2f s\n", s.w.size(), b / 1048576.0, s.n, (ggml_time_us() - t0) / 1e6);
    }
    if (!s.kv_buf) {
        std::vector<std::pair<ggml_tensor *, const llama_kv_cache *>> ts;
        bool in_ram = false;
        for (const llama_kv_cache * k : caches_of(c.memory)) { k->visit_tensors_fork([&](ggml_tensor * t) { ts.push_back({ t, k }); in_ram = in_ram || !t->buffer || ggml_backend_buffer_is_host(t->buffer); }); }
        if (in_ram || !make_parts(s, ts, s.kv_ctx, s.kv_buf, s.kv, 1, "the parts of the KV")) {
            s.kv_off = true;
            LLAMA_LOG_WARN("matrix split: %s: whole layers per card with this context\n", in_ram ? "the KV lies in RAM" : "the cards do not hold the KV's parts beside the KV");
            return false;
        }
        fresh = true;
    }
    ggml_backend_sched_synchronize(c.sched.get());
    const int64_t t1 = ggml_time_us();
    const size_t moved = move(s, c, s.kv, true);
    const int64_t t2 = ggml_time_us();
    point(s.w, true); point(s.kv, true);
    if (!s.sched) {
        ggml_backend_t             be[2] = { s.be.get(), c.backends.back() };
        ggml_backend_buffer_type_t bt[2] = { ggml_backend_get_default_buffer_type(s.be.get()), c.bufts.back() };
        s.sched.reset(ggml_backend_sched_new(be, bt, 2, c.max_nodes, /*parallel =*/ false, c.op_offload));
        for (int o = 0; o < 2; ++o) { s.res[o] = std::make_unique<llm_graph_result>(c.res[o]->get_max_nodes()); }
        fresh = true;
    }
    std::swap(c.sched, s.sched);
    for (int o = 0; o < 2; ++o) { std::swap(c.res[o], s.res[o]); }
    std::swap(c.active, s.active);
    if (fresh) { c.active = nullptr; }
    s.on = true;
    if (moved > 0) { LLAMA_LOG_WARN("matrix split: the answer runs on every card's parts: %.0f MiB of KV in %.1f ms\n", moved / 1048576.0, (t2 - t1) / 1e3); }
    return true;
}

void matrix_merge_fork(matrix_split_ctx & c) {
    const auto it = g_state.find(c.key);
    if (it == g_state.end() || !it->second.on) { return; }
    state & s = it->second;
    ggml_backend_sched_synchronize(c.sched.get());
    const int64_t t0 = ggml_time_us();
    point(s.w, false); point(s.kv, false);
    const size_t moved = move(s, c, s.kv, false);
    std::swap(c.sched, s.sched);
    for (int o = 0; o < 2; ++o) { std::swap(c.res[o], s.res[o]); }
    std::swap(c.active, s.active);
    s.on = false;
    if (moved > 0) { LLAMA_LOG_WARN("matrix split: whole layers per card again: %.0f MiB of KV in %.1f ms\n", moved / 1048576.0, (ggml_time_us() - t0) / 1e3); }
}

void matrix_split_drop_kv_fork(matrix_split_ctx & c) {
    const auto it = g_state.find(c.key);
    if (it == g_state.end()) { return; }
    matrix_merge_fork(c);
    state & s = it->second;
    if (s.sched) { ggml_backend_sched_reset(s.sched.get()); }
    s.active = nullptr;
    s.kv_off = false;
    s.kv.clear(); s.kv_buf.reset(); s.kv_ctx.reset();
}

void matrix_split_free_fork(matrix_split_ctx & c) {
    matrix_split_drop_kv_fork(c);
    g_state.erase(c.key);
}
