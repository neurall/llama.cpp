#pragma once
// Test (GGML_CUDA_TOUCH_CHECK=1, test-llama-archs --launch-memory): does a launch touch only the memory that the stream plan is told of (ggml_cuda_stream_unit_fork)?
// A launch that reads or writes anything else runs beside the one that owns that memory, and the recorded graph gives other numbers than the same nodes one by one:
// NaN in NemoChonk, GLM 5.3 Flash and MiniMax M3.1, slightly wrong numbers in Kimi K3.1. The note is made by rule, from the nodes; here it is measured. A launch runs, what
// changed must lie in what it says it writes. Then everything it does not name is set to zero and it runs again from the same start: it must write the same bytes.
// The memory of the whole graph goes to the host and back for every launch: for small test models
#include "ggml-streams-fork.h"
#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct ggml_cuda_touch_check_fork {
    const ggml_cgraph * g;
    cudaStream_t stream;
    std::vector<std::pair<char *, size_t>> areas;   // the graph's memory on the card, without weights
    std::vector<char> before, after, again, blank;

    static bool on() { static const bool v = getenv("GGML_CUDA_TOUCH_CHECK") && atoi(getenv("GGML_CUDA_TOUCH_CHECK")) != 0; return v; }

    ggml_cuda_touch_check_fork(const ggml_cgraph * g, cudaStream_t stream, ggml_backend_buffer_type_t card) : g(g), stream(stream) {
        std::map<ggml_backend_buffer_t, std::vector<std::pair<char *, char *>>> all;   // per allocation: no copy goes over two
        const auto put = [&](const ggml_tensor * t) {
            if (!t || !t->data || !ggml_nbytes(t)) { return; }
            const ggml_backend_buffer_t b = t->view_src && t->view_src->buffer ? t->view_src->buffer : t->buffer;
            if (!b || ggml_backend_buffer_get_usage(b) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS || ggml_backend_buffer_get_type(b) != card) { return; }
            char * lo = (char *) t->data, * hi = lo + ggml_nbytes(t);
            all[b].push_back({ lo, hi });
        };
        for (int i = 0; i < g->n_nodes; i++) {
            put(g->nodes[i]);
            for (const ggml_tensor * s : g->nodes[i]->src) { put(s); }
            put(ggml_cuda_convert_scratch(g->nodes[i]));
        }
        for (auto & [b, v] : all) {   // few pieces (hundreds of small copies took 24 s for one model), but not the large gaps, which are no node's (gemma3n: 87 s)
            std::sort(v.begin(), v.end());
            char * lo = v[0].first, * hi = v[0].second;
            for (const auto & r : v) {
                if (r.first > hi + (1 << 20)) { areas.push_back({ lo, (size_t) (hi - lo) }); lo = r.first; }
                hi = std::max(hi, r.second);
            }
            areas.push_back({ lo, (size_t) (hi - lo) });
        }
    }
    void save(std::vector<char> & to) const {
        size_t n = 0;
        for (const auto & a : areas) { n += a.second; }
        to.resize(n);
        char * p = to.data();
        for (const auto & a : areas) { CUDA_CHECK(cudaMemcpyAsync(p, a.first, a.second, cudaMemcpyDeviceToHost, stream)); p += a.second; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    void load(const std::vector<char> & from) const {   // in the launches' own stream: a plain copy of up to 64 KiB returns before it has landed
        const char * p = from.data();
        for (const auto & a : areas) { CUDA_CHECK(cudaMemcpyAsync(a.first, p, a.second, cudaMemcpyHostToDevice, stream)); p += a.second; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    char * address(size_t at) const { for (const auto & a : areas) { if (at < a.second) { return a.first + at; } at -= a.second; } return nullptr; }
    std::vector<char> inside(const std::vector<ggml_stream_range> & of) const {   // per byte of the saved memory
        std::vector<char> in(before.size(), 0);
        size_t n = 0;
        for (const auto & a : areas) {
            const uintptr_t lo = (uintptr_t) a.first, hi = lo + a.second;
            for (const auto & r : of) { if (r.lo < hi && r.hi > lo) { const uintptr_t x = std::max<uintptr_t>(r.lo, lo), y = std::min<uintptr_t>(r.hi, hi); memset(in.data() + n + (x - lo), 1, y - x); } }
            n += a.second;
        }
        return in;
    }
    std::string owners(const char * p) const {   // the nodes whose memory this is, also of later and earlier ones
        std::string s;
        int n = 0;
        for (int i = 0; i < g->n_nodes && n < 4; i++) {
            const ggml_tensor * t = g->nodes[i];
            if (t->data && p >= (const char *) t->data && p < (const char *) t->data + ggml_nbytes(t) && !t->view_src) { s += std::string(n++ ? ", " : "") + t->name + ":" + ggml_op_name(t->op); }
        }
        return n ? s : "no node's";
    }
    // the picks of a TOP_K have no order (top_k_cub: unsorted, determinism not guaranteed): compared as sets
    void order_picks(std::vector<char> & of, const std::vector<int> & members) const {
        for (int m : members) {
            const ggml_tensor * t = g->nodes[m];
            if (t->op != GGML_OP_TOP_K || !t->data) { continue; }
            size_t n = 0;
            for (const auto & a : areas) {
                const char * p = (const char *) t->data;
                if (p >= a.first && p + ggml_nbytes(t) <= a.first + a.second) {
                    int32_t * d = (int32_t *) (of.data() + n + (p - a.first));
                    for (int64_t r = 0; r < ggml_nrows(t); r++) { std::sort(d + r * t->ne[0], d + (r + 1) * t->ne[0]); }
                }
                n += a.second;
            }
        }
    }
    // the launch has run once, `before` was saved in front of it
    void check(const ggml_stream_unit & u, const std::vector<int> & members, const std::function<void()> & run) {
        std::string who;
        for (int m : members) { if (!ggml_cuda_is_view_or_noop(g->nodes[m])) { who += std::string(who.empty() ? "" : " + ") + ggml_op_name(g->nodes[m]->op) + "(" + g->nodes[m]->name + ")"; } }
        save(after);
        const std::vector<char> w = inside(u.writes), r = inside(u.reads);
        for (size_t i = 0; i < before.size(); i++) {
            if (before[i] != after[i] && !w[i]) { GGML_LOG_ERROR("launch memory: %s writes memory of %s and does not say so\n", who.c_str(), owners(address(i)).c_str()); break; }
        }
        std::vector<char> ran = after;
        order_picks(ran, members);
        const auto same = [&] { save(again); order_picks(again, members); for (size_t i = 0; i < before.size(); i++) { if (before[i] != after[i] && again[i] != ran[i]) { return false; } } return true; };
        const auto try_blank = [&](const std::function<bool(size_t)> & keep) {
            blank = before;
            for (size_t i = 0; i < blank.size(); i++) { if (!keep(i)) { blank[i] = 0; } }
            load(blank);
            run();
            return same();
        };
        if (!try_blank([&](size_t i) { return w[i] || r[i]; })) {
            if (!try_blank([](size_t) { return true; })) {
                GGML_LOG_WARN("launch memory: %s gives other bytes when it runs twice: not checked\n", who.c_str());
            } else {
                std::string from;
                for (int k = 0; k < g->n_nodes; k++) {   // which one: each node's memory alone
                    const ggml_tensor * t = g->nodes[k];
                    if (!t->data || t->view_src) { continue; }
                    const std::vector<char> of = inside({ { (uintptr_t) t->data, (uintptr_t) t->data + ggml_nbytes(t) } });
                    bool any = false;
                    for (size_t i = 0; i < of.size() && !any; i++) { any = of[i] && !w[i] && !r[i] && before[i]; }
                    if (any && !try_blank([&](size_t i) { return !of[i] || w[i] || r[i]; })) { from = owners((const char *) t->data); break; }
                }
                GGML_LOG_ERROR("launch memory: %s reads memory of %s and does not say so\n", who.c_str(), from.empty() ? "more than one node" : from.c_str());
            }
        }
        load(after);
    }
};
